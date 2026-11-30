//! Cross-check the shared contour solver against the public quadratic modal solver.

use fs_la::nonlinear_eig::beyn::{BeynOptions, Ellipse, beyn_with_cancel};
use fs_la::nonlinear_eig::{NonlinearEigError, PoleEvaluation, PoleOptions};
use fs_math::{c64::C64, det};
use std::time::Instant;

const MASS: [f64; 4] = [2.0, 0.0, 0.0, 1.0];
const DAMPING: [f64; 4] = [0.2, 0.05, 0.05, 0.1];
const STIFFNESS: [f64; 4] = [5.0, -1.0, -1.0, 3.0];
const EIGENVALUE_TOL: f64 = 1e-10;
const BACKWARD_ERROR_TOL: f64 = 1e-12;

fn pencil(
    s: C64,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<PoleEvaluation, NonlinearEigError> {
    if cancelled() {
        return Err(NonlinearEigError::Cancelled);
    }
    Ok(PoleEvaluation {
        matrix: (0..MASS.len())
            .map(|i| C64::from_re(STIFFNESS[i]) + s.scale(DAMPING[i]) + (s * s).scale(MASS[i]))
            .collect(),
        derivative: (0..MASS.len())
            .map(|i| C64::from_re(DAMPING[i]) + s.scale(2.0 * MASS[i]))
            .collect(),
        residual_scale: 8.0 + s.abs() + 3.0 * s.norm_sq(),
    })
}

#[test]
fn g1_beyn_matches_quadratic_dense_truth() {
    let started = Instant::now();
    let contour = Ellipse {
        center: C64::new(-0.05, 1.6),
        real_radius: 0.7,
        imaginary_radius: 0.8,
    };
    let options = BeynOptions {
        nodes: 64,
        probe_columns: 2,
        rank_relative_tolerance: 1e-9,
        count_tolerance: 0.1,
        quadrature_tolerance: 0.1,
        contour_min_reciprocal_condition: 1e-12,
        linear_residual_tolerance: 1e-12,
        svd_tolerance: 1e-13,
        svd_max_sweeps: 100,
        eigen_max_sweeps: 120,
        max_dimension: 2,
        max_dense_bytes: 2_000_000,
        max_work: 1_000_000_000,
        refinement: PoleOptions {
            spectral_scale: 1.0,
            step_tolerance: 1e-13,
            residual_tolerance: 1e-13,
            max_iterations: 24,
            max_dimension: 2,
            max_dense_bytes: 2_000_000,
            max_work: 100_000_000,
        },
    };
    let mut expected: Vec<_> = fs_modal::quadratic_eigenvalues(&MASS, &DAMPING, &STIFFNESS, 2)
        .expect("quadratic modal spectrum")
        .into_iter()
        .filter(|&value| contour.contains(value))
        .collect();
    assert_eq!(expected.len(), 2);
    let report = beyn_with_cancel(2, contour, &options, pencil, || false).expect("Beyn spectrum");
    assert_eq!(report.argument_count, expected.len());
    assert_eq!(report.rank, expected.len());
    assert_eq!(report.poles.len(), expected.len());
    let mut max_relative_error = 0.0_f64;
    let mut max_backward_error = 0.0_f64;
    for pole in &report.poles {
        let (index, reference) = expected
            .iter()
            .copied()
            .enumerate()
            .min_by(|(_, lhs), (_, rhs)| {
                (pole.value - *lhs)
                    .abs()
                    .total_cmp(&(pole.value - *rhs).abs())
            })
            .expect("one unused quadratic reference per pole");
        expected.remove(index);
        let relative_error = (pole.value - reference).abs() / reference.abs();
        assert!(
            relative_error <= EIGENVALUE_TOL,
            "{pole:?} vs {reference:?}"
        );
        max_relative_error = max_relative_error.max(relative_error);

        let [a, b, c, d]: [C64; 4] = pencil(pole.value, &mut || false)
            .expect("original quadratic pencil")
            .matrix
            .try_into()
            .expect("two-by-two pencil");
        let [x, y] = *pole.vector.as_slice() else {
            panic!("two-component original eigenvector");
        };
        let residual_sq = (a * x + b * y).norm_sq() + (c * x + d * y).norm_sq();
        let matrix_norm_sq = a.norm_sq() + b.norm_sq() + c.norm_sq() + d.norm_sq();
        let vector_norm_sq = x.norm_sq() + y.norm_sq();
        let backward_error = det::sqrt(residual_sq / (matrix_norm_sq * vector_norm_sq));
        assert!(
            backward_error <= BACKWARD_ERROR_TOL,
            "{pole:?}: {backward_error:e}"
        );
        max_backward_error = max_backward_error.max(backward_error);
    }
    println!(
        concat!(
            "{{\"suite\":\"irp-s1\",\"bead\":\"M1.5-W2\",\"test\":\"g1_beyn_matches_quadratic_dense_truth\",",
            "\"inputs\":{{\"problem\":\"quadratic\",\"dimension\":2,\"center\":[{},{}],\"radii\":[{},{}],\"nodes\":{},\"probes\":{}}},",
            "\"observed\":{{\"count\":{},\"rank\":{},\"max_relative_error\":{:e},\"max_backward_error\":{:e}}},",
            "\"tolerance\":{{\"relative_error\":{:e},\"backward_error\":{:e}}},\"verdict\":\"pass\",\"elapsed_s\":{}}}"
        ),
        contour.center.re,
        contour.center.im,
        contour.real_radius,
        contour.imaginary_radius,
        options.nodes,
        options.probe_columns,
        report.argument_count,
        report.rank,
        max_relative_error,
        max_backward_error,
        EIGENVALUE_TOL,
        BACKWARD_ERROR_TOL,
        started.elapsed().as_secs_f64()
    );
}
