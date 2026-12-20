use super::*;
use core::f64::consts::TAU;

fn air() -> Medium { Medium { density: 1.2, sound_speed: 343.0 } }

#[test]
fn g1_prepared_far_field_keeps_complex_steering_nulls_and_origin_phase() {
    // Two independently driven cells at half a wavelength, 1 kHz. A quarter
    // cycle drive offset steers the maximum to +30 degrees and a null to -30.
    let omega = TAU * 1000.0;
    let separation = 0.5 * air().sound_speed / 1000.0;
    let cells = [AreaSample { position_m: [-0.5 * separation, 0.0], area_m2: 1e-4,
        mode_shape: vec![1.0, 0.0] },
        AreaSample { position_m: [0.5 * separation, 0.0], area_m2: 1e-4,
        mode_shape: vec![0.0, 1.0] }];
    let source = PreparedSurface::new(&cells).unwrap();
    let velocities = [C64::ONE, C64::new(0.0, 1.0)];
    let prepared = source.prepare_coherent_radiation(omega, air(), &velocities, || false).unwrap();
    let z = 0.75_f64.sqrt();
    let directions = [[0.5, 0.0, z], [-0.5, 0.0, z], [0.0, 0.0, 1.0], [0.5, 0.0, -z]];
    let actual = prepared.far_field(&directions, 8, || false).unwrap();
    let scale = air().density * omega / TAU * 1e-4;
    let expected = C64::new(2.0_f64.sqrt() * scale, -2.0_f64.sqrt() * scale);
    assert!((actual[0] - expected).abs() < 2e-15 * expected.abs());
    assert!(actual[1].abs() < 2e-15 * expected.abs(), "opposite side must be a pressure null");
    assert!((actual[2] - C64::new(scale, -scale)).abs() < 2e-15 * expected.abs());
    assert_eq!(actual[3], C64::ZERO, "the rigid baffle blocks its lower half-space");

    let translation = [0.25, -0.4];
    let translated = cells.map(|mut cell| {
        for axis in 0..2 { cell.position_m[axis] += translation[axis]; }
        cell
    });
    let translated = PreparedSurface::new(&translated).unwrap();
    let clock = C64::new(0.7_f64.cos(), 0.7_f64.sin());
    let changed = translated.prepare_coherent_radiation(
        omega, air(), &velocities.map(|v| v * clock), || false).unwrap()
        .far_field(&directions, 8, || false).unwrap();
    for (index, d) in directions[..3].iter().enumerate() {
        let phase = -omega / air().sound_speed * (d[0] * translation[0] + d[1] * translation[1]);
        let reference = actual[index] * clock * C64::new(phase.cos(), phase.sin());
        assert!((changed[index] - reference).abs() < 5e-15 * expected.abs());
    }
}

#[test]
fn g1_prepared_far_field_integrates_to_the_existing_coherent_radiation_power() {
    let cells = surface(3);
    let source = PreparedSurface::new(&cells).unwrap();
    let velocities = [C64::new(0.7, -0.3), C64::new(-0.4, 0.5), C64::new(0.2, 0.8)];
    let (nodes, weights) = super::super::gauss_legendre(24);
    let mut directions = Vec::new();
    let mut solid_angles = Vec::new();
    for (&node, &weight) in nodes.iter().zip(&weights) {
        let z = 0.5 * (1.0 + node);
        let radial = (1.0 - z * z).sqrt();
        for azimuth in 0..48 {
            let angle = TAU * azimuth as f64 / 48.0;
            directions.push([radial * angle.cos(), radial * angle.sin(), z]);
            solid_angles.push(0.5 * weight * TAU / 48.0);
        }
    }
    for frequency in [100.0, 1000.0, 3000.0] {
        let omega = TAU * frequency;
        let prepared = source.prepare_coherent_radiation(omega, air(), &velocities, || false).unwrap();
        let fields = prepared.far_field(&directions, cells.len() * directions.len(), || false).unwrap();
        let measured: f64 = fields.iter().zip(&solid_angles)
            .map(|(p, w)| p.norm_sq() * w / (2.0 * air().density * air().sound_speed)).sum();
        let expected = source.coherent_radiated_power(omega, air(), &velocities, || false).unwrap().power_w;
        assert!((measured / expected - 1.0).abs() < 3e-12, "{frequency} Hz: {measured} vs {expected}");
    }
}

#[test]
fn g0_prepared_far_field_refuses_incomplete_motion_budget_and_invalid_directions() {
    let source = PreparedSurface::new(&surface(3)).unwrap();
    let velocity = [C64::ONE; 3];
    assert!(source.prepare_coherent_radiation(TAU * 1000.0, air(), &velocity[..2], || false).is_err());
    let prepared = source.prepare_coherent_radiation(TAU * 1000.0, air(), &velocity, || false).unwrap();
    assert!(matches!(prepared.far_field(&[[0.0, 0.0, 1.0]], 8, || false),
        Err(HelmholtzError::FarFieldBudget { required_evaluations: 9, maximum_evaluations: 8 })));
    assert!(prepared.far_field(&[[0.0, 0.0, 2.0]], 9, || false).is_err());
    assert!(matches!(prepared.far_field(&[[0.0, 0.0, 1.0]], 9, || true), Err(HelmholtzError::Cancelled)));
    let mut directions = [[0.0, 0.0, 1.0]; 129];
    directions[128][2] = 2.0;
    let mut polls = 0;
    // Cancellation at the second validation tile must precede the later bad
    // direction, without scanning the complete list or allocating an image.
    assert!(matches!(prepared.far_field(&directions, 9 * directions.len(), || {
        polls += 1;
        polls == 3
    }), Err(HelmholtzError::Cancelled)));
    assert!(prepared.far_field(&[], 0, || false).unwrap().is_empty());
}

fn work(z: &[C64], velocity: &[C64]) -> f64 {
    let n = velocity.len();
    let mut result = C64::ZERO;
    for i in 0..n { for j in 0..n {
        result = result + velocity[i].conj() * z[i*n+j] * velocity[j];
    } }
    0.5 * result.re
}

#[test]
fn cancelling_motion_has_positive_power_without_a_diagonal_loss_floor() {
    // Three NONOVERLAPPING equivalent discs (diameter 11.3 mm, spacing
    // 20 mm). Monopole and dipole moments cancel. The old self-cell rule
    // makes this perfectly resolved quadrupole supply acoustic energy.
    let area = 1e-4;
    let distance = 0.02;
    let cells: Vec<_> = [-1.0, 0.0, 1.0].into_iter().zip([1.0, -2.0, 1.0])
        .map(|(x, shape)| AreaSample { position_m: [x*distance, 0.0],
            area_m2: area, mode_shape: vec![shape] }).collect();
    let surface = PreparedSurface::new(&cells).unwrap();
    for hz in [100.0, 400.0, 1000.0] {
        let omega = TAU*hz;
        let old = surface.impedance(omega, air()).unwrap();
        let new = surface.power_consistent_impedance(omega, air()).unwrap();
        assert!(old[0].re < 0.0, "fixture must expose the old anti-damping at {hz} Hz");
        assert!(new[0].re > 0.0, "physical quadrupole must radiate at {hz} Hz");
        assert_eq!(new[0].im, old[0].im, "no change to singular reactance");
        // Independent positive outgoing angular power. With centres -d,0,d,
        // the far-field amplitude is -4*A*sin(k*d*direction_x/2)^2.
        // Integrate its SQUARE directly; do not form a cancelling sinc sum.
        let intervals = 256;
        let mut integral = 0.0;
        for i in 0..=intervals {
            let x = -1.0 + 2.0*i as f64/intervals as f64;
            let weight = if i==0 || i==intervals {1.0} else if i%2==0 {2.0} else {4.0};
            integral += weight * (0.5*omega/air().sound_speed*distance*x).sin().powi(4);
        }
        integral *= 2.0/(3.0*intervals as f64);
        let expected = 2.0*air().density*omega*omega*area*area/(PI*air().sound_speed)*integral;
        assert!((0.5*new[0].re/expected - 1.0).abs() < 2e-6,
            "{hz} Hz: matrix {} vs outgoing {expected}", 0.5*new[0].re);
    }
}

fn surface(fields: usize) -> Vec<AreaSample> {
    (0..9).map(|i| {
        let x = (i%3) as f64 - 1.0;
        let y = (i/3) as f64 - 1.0;
        AreaSample { position_m: [0.04*x, 0.035*y], area_m2: 1e-4*(1.0+0.13*i as f64),
            mode_shape: (0..fields).map(|m| if m==0 {1.0} else {
                ((m+1) as f64*(0.7*x+0.31*y+0.15)).sin()
            }).collect() }
    }).collect()
}

fn far_power(cells: &[AreaSample], velocity: &[C64], omega: f64, medium: Medium) -> f64 {
    // Independent angular pressure integration, not the impedance kernel.
    // Simpson in cos(theta), periodic midpoint trapezoid in azimuth.
    let (polar, azimuth) = (128, 96);
    let local: Vec<_> = cells.iter().map(|cell| {
        velocity.iter().zip(&cell.mode_shape).fold(C64::ZERO,
            |sum, (&v, &shape)| sum + v.scale(cell.area_m2*shape))
    }).collect();
    let mut integral = 0.0;
    for p in 0..=polar {
        let mu = p as f64/polar as f64;
        let transverse = (1.0-mu*mu).sqrt();
        let weight = if p==0 || p==polar {1.0} else if p%2==0 {2.0} else {4.0};
        for a in 0..azimuth {
            let angle = TAU*(a as f64+0.5)/azimuth as f64;
            let direction = [transverse*angle.cos(), transverse*angle.sin()];
            let mut volume = C64::ZERO;
            for (cell, &v) in cells.iter().zip(&local) {
                let phase = -omega/medium.sound_speed*(direction[0]*cell.position_m[0]
                    + direction[1]*cell.position_m[1]);
                volume = volume + v*C64::new(phase.cos(), phase.sin());
            }
            integral += weight*(volume.re*volume.re+volume.im*volume.im);
        }
    }
    integral * TAU/(3.0*polar as f64*azimuth as f64)
        * medium.density*omega*omega/(2.0*medium.sound_speed*TAU*TAU)
}

#[test]
fn complex_modal_work_matches_outgoing_power_with_all_128_fields() {
    for fields in [3, 128] {
        let cells = surface(fields);
        let prepared = PreparedSurface::new(&cells).unwrap();
        let velocity: Vec<_> = (0..fields).map(|i|
            C64::new((0.31*i as f64+0.4).cos(), (0.73*i as f64-0.2).sin())
                .scale(1.0/fields as f64)).collect();
        for hz in [80.0, 700.0, 2000.0] {
            let omega = TAU*hz;
            let z = prepared.power_consistent_impedance(omega, air()).unwrap();
            assert_eq!(z.len(), fields*fields);
            for i in 0..fields {for j in 0..fields {assert_eq!(z[i*fields+j],z[j*fields+i]);}}
            let expected = far_power(&cells, &velocity, omega, air());
            let got = work(&z, &velocity);
            assert!(got > 0.0 && (got/expected-1.0).abs() < 2e-6,
                "{fields} fields at {hz} Hz: {got} vs {expected}");
            let outgoing = prepared.coherent_radiated_power(omega, air(), &velocity, || false).unwrap();
            assert!((outgoing.power_w / expected - 1.0).abs() < 2e-6,
                "direct power with {fields} fields at {hz} Hz: {} vs {expected}", outgoing.power_w);
        }
    }
}

#[test]
fn signed_field_projection_preserves_the_new_power_and_old_reactance() {
    let cells = surface(3);
    let omega = TAU*420.0;
    let p = PreparedSurface::new(&cells).unwrap();
    let new = p.power_consistent_impedance(omega, air()).unwrap();
    let old = p.impedance(omega, air()).unwrap();
    assert!(new.iter().zip(&old).all(|(a,b)|a.im.to_bits()==b.im.to_bits()));
    let columns = [[0.4, -0.7, 0.2], [-0.5, 0.1, 0.9]];
    let projected: Vec<_> = cells.into_iter().map(|mut cell| {
        cell.mode_shape = columns.iter().map(|q|
            q.iter().zip(&cell.mode_shape).map(|(x,y)|x*y).sum()).collect();
        cell
    }).collect();
    let direct = PreparedSurface::new(&projected).unwrap()
        .power_consistent_impedance(omega, air()).unwrap();
    for i in 0..2 { for j in 0..2 {
        let mut expected = C64::ZERO;
        for a in 0..3 { for b in 0..3 {
            expected = expected + new[a*3+b].scale(columns[i][a]*columns[j][b]);
        } }
        assert!((direct[i*2+j]-expected).abs() < 2e-13*new[0].abs());
    } }
}

#[test]
fn self_resistance_is_the_regular_limit_not_a_finite_disk_correction() {
    let cell = AreaSample { position_m: [0.2, -0.3], area_m2: 2e-4,
        mode_shape: vec![-2.0, 0.0, 0.7] };
    let p = PreparedSurface::new(&[cell.clone()]).unwrap();
    for hz in [1e-3, 50.0, 1000.0] {
        let omega = TAU*hz;
        let z = p.power_consistent_impedance(omega, air()).unwrap();
        let factor = air().density*omega*omega/(TAU*air().sound_speed)*cell.area_m2*cell.area_m2;
        for i in 0..3 { for j in 0..3 {
            let expected = factor*cell.mode_shape[i]*cell.mode_shape[j];
            assert!((z[i*3+j].re-expected).abs() < 2e-14*factor);
        } }
        assert!(z[2].re < 0.0, "signed cross entries must NOT be clipped");
        assert_eq!(z[4], C64::ZERO, "zero physical field receives no loss floor");
    }
}

#[test]
fn new_image_preserves_scaling_and_refuses_unresolved_inputs() {
    let cells = surface(3);
    let prepared = PreparedSurface::new(&cells).unwrap();
    let omega = TAU*500.0;
    let base = prepared.power_consistent_impedance(omega, air()).unwrap();
    let mut scaled = cells;
    for cell in &mut scaled { cell.position_m=cell.position_m.map(|v|3.0*v+0.1);cell.area_m2*=9.0; }
    let large = PreparedSurface::new(&scaled).unwrap().power_consistent_impedance(omega/3.0,air()).unwrap();
    let dense = prepared.power_consistent_impedance(omega,Medium {density:2.4,..air()}).unwrap();
    for i in 0..base.len() {
        assert!((large[i]-base[i].scale(9.0)).abs() < 2e-12*base[0].abs());
        assert!((dense[i]-base[i].scale(2.0)).abs() < 2e-13*base[0].abs());
    }
    for omega in [0.0, -1.0, f64::NAN, f64::INFINITY, TAU*100_000.0] {
        assert!(prepared.power_consistent_impedance(omega,air()).is_err());
    }
    assert!(prepared.power_consistent_impedance(1.0,Medium {density:0.0,..air()}).is_err());
}

// Independent positive angular integral for an equally spaced order-L
// difference source: |sum_j (-1)^j C(L,j) exp(-i j t mu)|^2
// = [2 sin(t mu/2)]^(2L). No near-unit sinc subtraction occurs here.
fn difference_power(order: usize, phase: f64) -> f64 {
    let intervals = 2048;
    let mut integral = 0.0;
    for i in 0..=intervals {
        let mu = i as f64 / intervals as f64;
        let weight = if i == 0 || i == intervals { 1.0 }
            else if i % 2 == 0 { 2.0 } else { 4.0 };
        integral += weight * (2.0 * (0.5 * phase * mu).sin()).powi(2 * order as i32);
    }
    integral / (3.0 * intervals as f64)
}

#[test]
fn g1_weak_quadrupole_radiation_survives_subtractive_sinc_roundoff() {
    let area = 1e-4;
    let spacing = 0.02;
    let cells: Vec<_> = [-1.0, 0.0, 1.0].into_iter().zip([1.0, -2.0, 1.0])
        .map(|(x, shape)| AreaSample {
            position_m: [x * spacing, 0.0], area_m2: area, mode_shape: vec![shape],
        }).collect();
    let surface = PreparedSurface::new(&cells).unwrap();
    for hz in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0] {
        let omega = TAU * hz;
        let value = surface.power_consistent_impedance(omega, air()).unwrap()[0];
        let scale = air().density * omega * omega / (TAU * air().sound_speed);
        let expected = scale * area * area
            * difference_power(2, omega * spacing / air().sound_speed);
        assert!(value.re > 0.0, "quadrupole became active at {hz} Hz: {value:?}");
        assert!((value.re / expected - 1.0).abs() < 2e-10,
            "{hz} Hz: resistance {} vs independent outgoing {expected}", value.re);
        let old = surface.impedance(omega, air()).unwrap()[0];
        assert_eq!(value.im.to_bits(), old.im.to_bits(), "reactance changed");
    }
}

#[test]
fn g1_multipole_order_sets_the_physical_low_frequency_power_without_a_loss_floor() {
    // Dyadic areas/positions retain the exact zero moments in the supplied
    // floating-point data. Otherwise their own rounding is a real monopole
    // contribution at sufficiently tiny k, not a kernel defect.
    let area = 1.0 / 16_384.0;
    let spacing = 1.0 / 64.0;
    for coefficients in [vec![1.0, -1.0], vec![1.0, -2.0, 1.0],
        vec![1.0, -4.0, 6.0, -4.0, 1.0]] {
        let order = coefficients.len() - 1;
        let cells: Vec<_> = coefficients.into_iter().enumerate().map(|(i, coefficient)| {
            AreaSample { position_m: [(i as f64 - 0.5 * order as f64) * spacing, 0.0],
                area_m2: area, mode_shape: vec![coefficient, -2.0 * coefficient] }
        }).collect();
        let prepared = PreparedSurface::new(&cells).unwrap();
        for hz in [0.001, 0.1, 10.0] {
            let omega = TAU * hz;
            let z = prepared.power_consistent_impedance(omega, air()).unwrap();
            let expected = air().density * omega * omega / (TAU * air().sound_speed)
                * area * area * difference_power(order, omega * spacing / air().sound_speed);
            assert!(z[0].re > 0.0 && (z[0].re / expected - 1.0).abs() < 2e-10,
                "order {order} at {hz} Hz: {} vs {expected}", z[0].re);
            assert!((z[1].re / expected + 2.0).abs() < 4e-10);
            assert_eq!(z[1], z[2], "signed mutual reaction must stay reciprocal");
            assert!((z[3].re / expected - 4.0).abs() < 8e-10);
        }
    }
}

#[test]
fn g3_moment_gram_matches_sinc_across_the_branch_and_preserves_reference_frames() {
    let cells = surface(3);
    let prepared = PreparedSurface::new(&cells).unwrap();
    for kd in [0.49, 0.5, 0.500_001, 0.6] {
        let k = kd / prepared.maximum_distance_m();
        let omega = k * air().sound_speed;
        let scale = air().density * omega * k / TAU;
        let actual = prepared.power_consistent_impedance(omega, air()).unwrap();
        let gram = resistance::matrix(&prepared, k, scale).unwrap();
        for row in 0..3 {
            for column in 0..3 {
                let mut direct = 0.0;
                for a in &cells {
                    for b in &cells {
                        let phase = k * (a.position_m[0] - b.position_m[0])
                            .hypot(a.position_m[1] - b.position_m[1]);
                        let sinc = if phase == 0.0 { 1.0 } else { phase.sin() / phase };
                        direct += scale * a.area_m2 * b.area_m2
                            * a.mode_shape[row] * b.mode_shape[column] * sinc;
                    }
                }
                let tolerance = 2e-12 * actual[0].re;
                assert!((actual[row * 3 + column].re - direct).abs() < tolerance);
                assert!((gram[row * 3 + column] - direct).abs() < tolerance);
            }
        }
    }
    let mut transformed = cells;
    for cell in &mut transformed {
        let [x, y] = cell.position_m;
        cell.position_m = [-y + 2.0, x - 4.0];
    }
    transformed.reverse();
    let omega = 30.0;
    let original = prepared.power_consistent_impedance(omega, air()).unwrap();
    let changed = PreparedSurface::new(&transformed).unwrap()
        .power_consistent_impedance(omega, air()).unwrap();
    let replay = prepared.power_consistent_impedance(omega, air()).unwrap();
    for i in 0..original.len() {
        assert!((changed[i].re - original[i].re).abs() < 2e-12 * original[0].re);
        assert_eq!(replay[i], original[i], "cached source moments changed replay");
    }
}

#[test]
fn g1_direct_power_preserves_multipoles_combined_from_separate_modal_coordinates() {
    let area = 1.0 / 16_384.0;
    let spacing = 1.0 / 64.0;
    for coefficients in [
        vec![1.0, -1.0],
        vec![1.0, -2.0, 1.0],
        vec![1.0, -4.0, 6.0, -4.0, 1.0],
    ] {
        let modes = coefficients.len();
        let order = modes - 1;
        // Unlike the signed-field tests above, each point has its OWN modal
        // coordinate. All cancellation now happens in the supplied velocity,
        // after a rounded resistance matrix has already lost the quiet power.
        let cells: Vec<_> = (0..modes)
            .map(|point| AreaSample {
                position_m: [(point as f64 - 0.5 * order as f64) * spacing, 0.0],
                area_m2: area,
                mode_shape: (0..modes).map(|mode| if mode == point { 1.0 } else { 0.0 }).collect(),
            })
            .collect();
        let prepared = PreparedSurface::new(&cells).unwrap();
        let phase = C64::new(1.0, 0.75);
        let velocity: Vec<_> = coefficients.iter().map(|&v| phase.scale(v)).collect();
        for hz in [0.001, 0.1, 10.0] {
            let omega = TAU * hz;
            let actual = prepared.coherent_radiated_power(omega, air(), &velocity, || false).unwrap();
            let expected = 0.5 * air().density * omega * omega / (TAU * air().sound_speed)
                * area * area * phase.norm_sq()
                * difference_power(order, omega * spacing / air().sound_speed);
            assert!(actual.power_w > 0.0 && (actual.power_w / expected - 1.0).abs() < 2e-10,
                "order {order} at {hz} Hz: {} vs {expected}", actual.power_w);
            assert!(actual.angular_truncation_bound_w.is_finite()
                && actual.angular_truncation_bound_w >= 0.0);
            if hz == 0.001 && order >= 2 {
                let real_velocity: Vec<_> = coefficients.iter().map(|&v| C64::from_re(v)).collect();
                let rounded = work(&prepared.power_consistent_impedance(omega, air()).unwrap(),
                    &real_velocity);
                let expected_real = expected / phase.norm_sq();
                assert!((rounded / expected_real - 1.0).abs() > 0.1,
                    "fixture must expose matrix quadratic-form cancellation: {rounded} vs {expected_real}");
            }
        }
    }
}

#[test]
fn g2_dark_modal_pair_preserves_the_analytic_single_cell_residual() {
    // Both modes move the whole surface almost identically. Opposite source
    // phasors cancel every cell except a known, weak point-area monopole.
    // This tests the area products AND the cached spatial projection: keeping
    // DD only in the final modal sum cannot recover their rounded-away bits.
    let phase = C64::new(1.0, 0.75);
    for residual in [2.0_f64.powi(-30), 2.0_f64.powi(-44)] {
        let cells = vec![
            AreaSample { position_m: [-0.037, 0.011], area_m2: 0.00013,
                mode_shape: vec![1.0, 1.0 + residual] },
            AreaSample { position_m: [0.023, -0.019], area_m2: 0.00017,
                mode_shape: vec![0.7, 0.7] },
            AreaSample { position_m: [0.051, 0.029], area_m2: 0.00011,
                mode_shape: vec![-1.2, -1.2] },
        ];
        let prepared = PreparedSurface::new(&cells).unwrap();
        for kd in [0.001, 0.1, 0.5, 0.500_001, 1.0] {
            let omega = kd / prepared.maximum_distance_m() * air().sound_speed;
            let observed = prepared.coherent_radiated_power(
                omega, air(), &[phase, phase.scale(-1.0)], || false).unwrap();
            let volume = cells[0].area_m2 * residual;
            let expected = air().density * omega * omega / (2.0 * TAU * air().sound_speed)
                * volume * volume * phase.norm_sq();
            assert!(observed.power_w > 0.0
                && (observed.power_w / expected - 1.0).abs() < 2e-10,
                "residual {residual}, kD {kd}: {} vs {expected}", observed.power_w);
        }
    }
}

#[test]
fn g2_single_cell_keeps_area_product_residuals_until_modal_superposition() {
    let residual = 2.0_f64.powi(-44);
    let cell = AreaSample { position_m: [0.0, 0.0], area_m2: 0.00013,
        mode_shape: vec![1.0, 1.0 + residual] };
    let prepared = PreparedSurface::new(&[cell.clone()]).unwrap();
    let omega = TAU * 100.0;
    let observed = prepared.coherent_radiated_power(
        omega, air(), &[C64::from_re(1.0), C64::from_re(-1.0)], || false).unwrap();
    let volume = cell.area_m2 * residual;
    let expected = air().density * omega * omega / (2.0 * TAU * air().sound_speed)
        * volume * volume;
    assert!((observed.power_w / expected - 1.0).abs() < 2e-14,
        "{} vs {expected}", observed.power_w);
}

#[test]
fn g1_complex_quadrature_sources_require_both_opposite_azimuths() {
    let area = 1e-6;
    let cells = [
        AreaSample { position_m: [0.0, -0.0625], area_m2: area, mode_shape: vec![1.0, 0.0] },
        AreaSample { position_m: [0.0, 0.0625], area_m2: area, mode_shape: vec![0.0, 1.0] },
    ];
    let prepared = PreparedSurface::new(&cells).unwrap();
    let velocity = [C64::ONE, C64::new(0.0, 1.0)];
    // The cross power integrates to zero for quadrature source phases. The
    // individual directional powers are NOT pi-periodic: the retained angles
    // have nonnegative y, deliberately making a missing opposite partner fail.
    for kd in [0.2, 0.5, 0.500_001, 1.5, 6.0] {
        let omega = kd / prepared.maximum_distance_m() * air().sound_speed;
        let actual = prepared.coherent_radiated_power(omega, air(), &velocity, || false).unwrap();
        let expected = air().density * omega * omega / (TAU * air().sound_speed) * area * area;
        assert!((actual.power_w / expected - 1.0).abs() < 3e-13,
            "kd={kd}: {} vs {expected}", actual.power_w);
        let reversed_clock = prepared.coherent_radiated_power(
            omega, air(), &[velocity[0].conj(), velocity[1].conj()], || false).unwrap();
        assert!((reversed_clock.power_w / expected - 1.0).abs() < 3e-13);
    }
}

#[test]
fn g1_direct_power_matches_independent_far_field_and_well_conditioned_modal_work() {
    let cells = surface(3);
    let prepared = PreparedSurface::new(&cells).unwrap();
    let velocity = [C64::new(0.7, -0.3), C64::new(-0.4, 0.5), C64::new(0.2, 0.8)];
    for kd in [0.49, 0.5, 0.500_001, 0.8, 3.0, 6.0] {
        let omega = kd / prepared.maximum_distance_m() * air().sound_speed;
        let actual = prepared.coherent_radiated_power(omega, air(), &velocity, || false).unwrap();
        let outgoing = far_power(&cells, &velocity, omega, air());
        let matrix = work(&prepared.power_consistent_impedance(omega, air()).unwrap(), &velocity);
        assert!(actual.power_w > 0.0);
        assert!((actual.power_w / outgoing - 1.0).abs() < 2e-6,
            "kd={kd}: {} vs outgoing {outgoing}", actual.power_w);
        assert!((actual.power_w / matrix - 1.0).abs() < 2e-12,
            "kd={kd}: {} vs matrix {matrix}", actual.power_w);
        assert!(actual.angular_truncation_bound_w.is_finite()
            && actual.angular_truncation_bound_w >= 0.0);
        if kd >= 3.0 {
            assert!(actual.angular_directions > 153, "larger sources need increased angular order");
        }
    }
}

#[test]
fn g3_direct_power_preserves_basis_source_order_reference_frame_and_clock() {
    let cells = surface(3);
    let prepared = PreparedSurface::new(&cells).unwrap();
    let velocity = [C64::new(0.7, -0.3), C64::new(-0.4, 0.5), C64::new(0.2, 0.8)];
    let changed: Vec<_> = cells.iter().rev().map(|cell| {
        let [x, y] = cell.position_m;
        AreaSample {
            position_m: [2.0 - y, x - 4.0],
            area_m2: cell.area_m2,
            // phi'_1 = phi_1 + phi_0/2; phi'_2 = -2 phi_2.
            mode_shape: vec![cell.mode_shape[0], cell.mode_shape[1] + 0.5 * cell.mode_shape[0],
                -2.0 * cell.mode_shape[2]],
        }
    }).collect();
    let transformed = PreparedSurface::new(&changed).unwrap();
    let transformed_velocity = [velocity[0] - velocity[1].scale(0.5), velocity[1], velocity[2].scale(-0.5)];
    let phase = C64::new(0.7_f64.cos(), 0.7_f64.sin());
    for kd in [0.2, 0.500_001, 4.0] {
        let omega = kd / prepared.maximum_distance_m() * air().sound_speed;
        let baseline = prepared.coherent_radiated_power(omega, air(), &velocity, || false).unwrap();
        let changed = transformed.coherent_radiated_power(omega, air(), &transformed_velocity, || false).unwrap();
        let shifted = prepared.coherent_radiated_power(omega, air(), &velocity.map(|v| v * phase), || false).unwrap();
        let dense = prepared.coherent_radiated_power(omega, Medium { density: 2.4, ..air() }, &velocity, || false).unwrap();
        assert!((changed.power_w / baseline.power_w - 1.0).abs() < 3e-12);
        assert!((shifted.power_w / baseline.power_w - 1.0).abs() < 3e-13);
        assert!((dense.power_w / baseline.power_w - 2.0).abs() < 5e-13);
        assert_eq!(prepared.coherent_radiated_power(omega, air(), &velocity, || false).unwrap(), baseline);
    }
}

#[test]
fn g0_direct_power_single_point_nulls_cancellation_and_refusals() {
    let area = 2e-4;
    let single = PreparedSurface::new(&[AreaSample {
        position_m: [1.0, -2.0], area_m2: area, mode_shape: vec![1.0, -2.0, 0.5],
    }]).unwrap();
    let velocity = [C64::new(1.0, 1.0), C64::new(0.25, -0.5), C64::new(-2.0, 1.0)];
    let omega = TAU * 100.0;
    let actual = single.coherent_radiated_power(omega, air(), &velocity, || false).unwrap();
    let expected = air().density * omega * omega / (2.0 * TAU * air().sound_speed)
        * area * area * C64::new(-0.5, 2.5).norm_sq();
    assert!((actual.power_w / expected - 1.0).abs() < 3e-14);
    assert_eq!(actual.angular_directions, 1);
    assert_eq!(actual.angular_truncation_bound_w, 0.0);
    let null = single.coherent_radiated_power(omega, air(), &[C64::ONE, C64::from_re(0.5), C64::ZERO], || false).unwrap();
    assert_eq!(null.power_w, 0.0, "a physical null receives no loss floor");

    let prepared = PreparedSurface::new(&surface(3)).unwrap();
    for kd in [0.2, 4.0] {
        let omega = kd / prepared.maximum_distance_m() * air().sound_speed;
        assert!(matches!(prepared.coherent_radiated_power(omega, air(), &velocity, || true),
            Err(HelmholtzError::Cancelled)));
        let mut polls = 0;
        let interrupted = prepared.coherent_radiated_power(omega, air(), &velocity, || {
            polls += 1;
            polls == 5
        });
        assert!(matches!(interrupted, Err(HelmholtzError::Cancelled)));
        assert_eq!(polls, 5);
        assert!(prepared.coherent_radiated_power(omega, air(), &velocity, || false).is_ok());
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(prepared.coherent_radiated_power(bad, air(), &velocity, || false).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(prepared.coherent_radiated_power(omega, air(), &[C64::from_re(bad); 3], || false).is_err());
    }
    assert!(prepared.coherent_radiated_power(omega, air(), &velocity[..2], || false).is_err());
    assert!(prepared.coherent_radiated_power(omega, Medium { density: 0.0, ..air() }, &velocity, || false).is_err());
    assert!(matches!(prepared.coherent_radiated_power(TAU * 100_000.0, air(), &velocity, || false),
        Err(HelmholtzError::TooCoarse { .. })));
    // Tiny cells satisfy the wavelength gate, but this wide separation needs
    // more directions than the explicitly bounded angular solver permits.
    let wide = PreparedSurface::new(&[
        AreaSample { position_m: [0.0, 0.0], area_m2: 1e-8, mode_shape: vec![1.0] },
        AreaSample { position_m: [1.0, 0.0], area_m2: 1e-8, mode_shape: vec![1.0] },
    ]).unwrap();
    let unresolved_omega = (MAX_RAYLEIGH_POWER_POLAR_ORDER as f64 + 1.0) * air().sound_speed;
    assert!(wide.equivalent_disc_ppw(unresolved_omega, air()).unwrap() > MIN_PANELS_PER_WAVELENGTH);
    assert!(matches!(wide.coherent_radiated_power(unresolved_omega, air(), &[C64::ONE], || false),
        Err(HelmholtzError::BadParameter { what: "Rayleigh outgoing power requires a higher angular order" })));
}

#[test]
fn g3_diagonal_radiation_resistance_streams_a_refined_surface() {
    // Split both weights into identical subcells. The signed cancellation
    // and power must survive even across the dense preparation limit.
    let n = MAX_DIAGONAL_RADIATION_CELLS;
    let xy = [[0., 0.], [0.075, 0.]];
    let a = [0.0004, 0.0002];
    let v = [1., -1.5];
    let w = TAU * 500.;
    let pair = diagonal_radiation_resistance(&xy, &a, &v, w, air(), 2).unwrap();
    let fine = diagonal_radiation_resistance(
        &xy.repeat(n / 2),
        &a.map(|x| x / (n / 2) as f64).repeat(n / 2),
        &v.repeat(n / 2),
        w,
        air(),
        2,
    )
    .unwrap();
    assert!((fine.resistance_per_s / pair.resistance_per_s - 1.).abs() < 1e-12);
    assert!(diagonal_radiation_resistance(
        &vec![xy[0]; n + 1], &vec![a[0]; n + 1], &vec![v[0]; n + 1], w, air(), 2
    ).is_err());
}

#[test]
fn g1_diagonal_radiation_resistance_matches_power_consistent_impedance_and_high_kd_sinc() {
    // 1. Low- and mid-kd comparison against PreparedSurface::power_consistent_impedance
    // on both monopole and cancelling quadrupole fields across the kd = 0.5 boundary.
    let area = 1.0e-4;
    let d = 0.02;
    let positions = [[-d, 0.0], [0.0, 0.0], [d, 0.0]];
    let areas = [area; 3];
    for shape in [[1.0, 1.0, 1.0], [1.0, -2.0, 1.0], [1.0, 0.0, -1.0]] {
        let cells: Vec<_> = positions
            .iter()
            .zip(shape)
            .map(|(&p, s)| AreaSample {
                position_m: p,
                area_m2: area,
                mode_shape: vec![s],
            })
            .collect();
        let surface = PreparedSurface::new(&cells).unwrap();
        for hz in [50.0, 400.0, 2000.0, 4000.0] {
            let omega = TAU * hz;
            let z = surface.power_consistent_impedance(omega, air()).unwrap();
            let one = diagonal_radiation_resistance(&positions, &areas, &shape, omega, air(), 1)
                .unwrap();
            let two = diagonal_radiation_resistance(&positions, &areas, &shape, omega, air(), 2)
                .unwrap();
            assert!(
                (one.resistance_per_s / z[0].re - 1.0).abs() < 1.0e-12,
                "shape={shape:?} hz={hz}: {} vs {}",
                one.resistance_per_s,
                z[0].re
            );
            assert!((one.loss_factor - one.resistance_per_s / omega).abs() < 1.0e-15);
            assert_eq!(two.resistance_per_s, 2.0 * one.resistance_per_s);
            assert_eq!(two.loss_factor, 2.0 * one.loss_factor);
        }
    }

    // 2. High-kd (kd ~ 88, matching a 2.0 m piano soundboard at 2400 Hz)
    // verified directly against exact pairwise sinc(k |x_i - x_j|).
    let mut high_pos = Vec::new();
    let mut high_area = Vec::new();
    let mut high_shape = Vec::new();
    for ix in 0..5 {
        for iy in 0..5 {
            let x = 0.35 * ix as f64;
            let y = 0.35 * iy as f64;
            high_pos.push([x, y]);
            high_area.push(1.0e-4);
            high_shape.push(((ix as f64 + 1.0) * 1.1).sin() * ((iy as f64 + 1.0) * 0.7).cos());
        }
    }
    let omega = TAU * 2400.0;
    let medium = air();
    let k = omega / medium.sound_speed;
    let res = diagonal_radiation_resistance(&high_pos, &high_area, &high_shape, omega, medium, 2)
        .unwrap();
    assert!(res.acoustic_size_kd > 80.0, "kd={}", res.acoustic_size_kd);
    let mut sinc_sum = 0.0;
    for i in 0..high_pos.len() {
        let wi = high_area[i] * high_shape[i];
        sinc_sum += wi * wi;
        for j in (i + 1)..high_pos.len() {
            let wj = high_area[j] * high_shape[j];
            let r = (high_pos[i][0] - high_pos[j][0]).hypot(high_pos[i][1] - high_pos[j][1]);
            let kr = k * r;
            let sinc = if kr == 0.0 { 1.0 } else { kr.sin() / kr };
            sinc_sum += 2.0 * wi * wj * sinc;
        }
    }
    let exact = 2.0 * (medium.density * omega / (2.0 * PI)) * k * sinc_sum;
    assert!(
        (res.resistance_per_s / exact - 1.0).abs() < 1.0e-12,
        "high-kd mismatch: {} vs {exact} (rel {:.3e})",
        res.resistance_per_s,
        (res.resistance_per_s / exact - 1.0).abs()
    );

    // 3. Medium scaling and strict refusals.
    let double_rho = Medium { density: 2.0 * medium.density, ..medium };
    let res_2x =
        diagonal_radiation_resistance(&high_pos, &high_area, &high_shape, omega, double_rho, 2)
            .unwrap();
    assert!((res_2x.resistance_per_s / res.resistance_per_s - 2.0).abs() < 1.0e-14);
    assert!(diagonal_radiation_resistance(&positions, &areas, &[1.0; 3], TAU * 500.0, air(), 0).is_err());
    assert!(diagonal_radiation_resistance(&positions, &areas, &[1.0; 3], TAU * 500.0, air(), 3).is_err());
    assert!(matches!(
        diagonal_radiation_resistance(&positions, &areas, &[1.0; 3], TAU * 100_000.0, air(), 2),
        Err(HelmholtzError::TooCoarse { .. })
    ));
}
