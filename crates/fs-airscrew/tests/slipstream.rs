//! Fixed-disk spatial wash: physical support, frame covariance and signal layout.

#![allow(clippy::float_cmp)]

use fs_airscrew::slipstream::{AxialSlipstream, incident_matrix};

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2.0e-14 * expected.abs().max(1.0),
        "actual {actual:e}, expected {expected:e}"
    );
}

#[test]
fn legacy_two_radius_law_retains_disk_upstream_downstream_and_support_limits() {
    let disk = AxialSlipstream::new([0.0; 3], [1.0, 0.0, 0.0], 2.0, 2.0).unwrap();
    let half_radius_term = 1.0 / 5.0_f64.sqrt();
    let radius_term = std::f64::consts::FRAC_1_SQRT_2;
    // These dimensional samples independently pin the retained actuator-disk
    // law: v_i at the disk, weaker upstream, stronger downstream, no extra 2.
    for (point, expected) in [
        ([0.0, 0.5, 0.5], 1.0),
        ([1.0, 0.0, 0.0], 1.0 - half_radius_term),
        ([-1.0, 0.0, 0.0], 1.0 + half_radius_term),
        ([2.0, 0.0, 0.0], 1.0 - radius_term),
        ([-2.0, 0.0, 0.0], 1.0 + radius_term),
    ] {
        near(disk.factor_at(point).unwrap(), expected);
    }
    assert!(disk.factor_at([3.999, 0.0, 0.0]).unwrap() > 0.0);
    assert!(disk.factor_at([-3.999, 0.0, 0.0]).unwrap() > 1.0);
    assert_eq!(disk.factor_at([0.0, 1.999, 0.0]).unwrap(), 1.0);
    for point in [
        [4.0, 0.0, 0.0],
        [-4.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, -2.0],
        [0.0, 1.5, 1.5],
    ] {
        assert_eq!(disk.factor_at(point).unwrap(), 0.0, "point {point:?}");
    }
}

#[test]
fn canted_translated_disks_preserve_wash_across_scales_and_vertical_separation() {
    // Rotate an x-axis disk about y: (x,y,z) -> (0.6x+0.8z,y,-0.8x+0.6z).
    // Keeping both transverse coordinates tests actual disk-plane overlap.
    let axis = [0.6, 0.0, -0.8];
    for scale in [1.0e-150, 1.0, 1.0e150] {
        let center = [2.0 * scale, -3.0 * scale, 4.0 * scale];
        let disk = AxialSlipstream::new(center, axis, scale, 2.0).unwrap();
        for (offset, expected) in [
            ([0.4, 0.2, 0.3], 1.0 - 0.4 / 1.16_f64.sqrt()),
            ([-0.5, 0.3, -0.4], 1.0 + 1.0 / 5.0_f64.sqrt()),
            ([0.0, 0.0, 1.1], 0.0),
        ] {
            let rotated = [
                0.6 * offset[0] + 0.8 * offset[2],
                offset[1],
                -0.8 * offset[0] + 0.6 * offset[2],
            ];
            let point = core::array::from_fn(|j| center[j] + scale * rotated[j]);
            near(disk.factor_at(point).unwrap(), expected);
        }
    }
}

#[test]
fn unequal_disks_produce_sample_major_vector_rows_and_additive_wash() {
    let disks = [
        AxialSlipstream::new([0.0; 3], [1.0, 0.0, 0.0], 2.0, 2.0).unwrap(),
        AxialSlipstream::new([0.0, 0.25, 0.0], [0.0, 0.0, -1.0], 1.0, 4.0).unwrap(),
    ];
    let points = [[0.0; 3], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
    let matrix = incident_matrix(&disks, &points).unwrap();
    let downstream = 1.0 + 1.0 / 5.0_f64.sqrt();
    let upstream = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
    let expected = [
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, downstream, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.0, -upstream,
    ];
    assert_eq!(matrix.len(), expected.len());
    for (&actual, expected) in matrix.iter().zip(expected) {
        near(actual, expected);
    }
    // Feed unequal disk-induced velocities exactly as AffineSignal consumes
    // them. At sample 1 the smaller second disk has no radial overlap.
    let expected_velocity = [
        2.0,
        0.0,
        -3.0,
        2.0 * downstream,
        0.0,
        0.0,
        2.0,
        0.0,
        -3.0 * upstream,
    ];
    for (row, expected) in matrix.chunks_exact(2).zip(expected_velocity) {
        near(2.0 * row[0] + 3.0 * row[1], expected);
    }
}

#[test]
fn malformed_geometry_empty_maps_and_unrepresentable_displacements_refuse() {
    let origin = [0.0; 3];
    let axis = [1.0, 0.0, 0.0];
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(AxialSlipstream::new(origin, axis, bad, 2.0).is_err());
        assert!(AxialSlipstream::new(origin, axis, 1.0, bad).is_err());
    }
    for bad_axis in [
        [0.0; 3],
        [2.0, 0.0, 0.0],
        [f64::NAN, 0.0, 0.0],
        [0.0, f64::INFINITY, 0.0],
    ] {
        assert!(AxialSlipstream::new(origin, bad_axis, 1.0, 2.0).is_err());
    }
    assert!(AxialSlipstream::new([0.0, f64::NAN, 0.0], axis, 1.0, 2.0).is_err());
    let disk = AxialSlipstream::new(origin, axis, 1.0, 2.0).unwrap();
    assert!(disk.factor_at([0.0, 0.0, f64::INFINITY]).is_err());
    assert!(incident_matrix(&[], &[origin]).is_err());
    assert!(incident_matrix(std::slice::from_ref(&disk), &[]).is_err());
    assert!(incident_matrix(&[disk], &[[f64::NAN, 0.0, 0.0]]).is_err());

    let far = AxialSlipstream::new([f64::MAX, 0.0, 0.0], axis, 1.0, 2.0).unwrap();
    assert!(far.factor_at([-f64::MAX, 0.0, 0.0]).is_err());
    let tiny = AxialSlipstream::new(origin, axis, 1.0e-308, 2.0).unwrap();
    assert!(tiny.factor_at([1.0e308, 0.0, 0.0]).is_err());
}

#[test]
fn weak_upstream_induction_survives_subtractive_cancellation() {
    let disk = AxialSlipstream::new([0.0; 3], [1.0, 0.0, 0.0], 1.0, 1.0e9).unwrap();
    let actual = disk.factor_at([1.0e8, 0.0, 0.0]).unwrap();
    // The independent far-upstream expansion is 1/(2*x^2) + O(x^-4).
    // At x=1e8 the relative correction is below one f64 ulp, but evaluating
    // 1-x/hypot(x,1) directly would round this nonzero induction to zero.
    let expected = 5.0e-17;
    assert!(actual > 0.0);
    assert!((actual / expected - 1.0).abs() < 4.0e-15, "{actual:e}");
}
