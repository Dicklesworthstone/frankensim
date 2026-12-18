//! Common tangent-disk algebra for damaged-area rigid Coulomb contact.
//!
//! The cohesive owner supplies its original path integral of damage times
//! compressive pressure. Receiving mechanical owners supply sourced static or
//! kinetic coefficients and solve `t = project(t + k delta_g, mu P)` jointly
//! with their native motion. The positive numerical scale k is not a spring:
//! the zero of this map is the unregularized rigid-friction inclusion.
//! No additional storage, slip state or material coefficient is inferred.

use super::CohesiveError;

/// Euclidean projection onto the closed two-dimensional friction disk together
/// with the norm of the original trial effort.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TangentDiskProjection {
    /// Projected tangent effort inside the disk of radius `capacity`.
    pub projected: [f64; 2],
    /// Euclidean norm of the original unprojected trial effort.
    pub input_norm: f64,
}

/// Euclidean projection onto the closed two-dimensional friction disk.
/// Input and capacity must use the same units (traction or integrated force).
/// Preserves an interior input exactly; the zero-capacity disk returns zero.
pub fn project_tangent_disk(input: [f64; 2], capacity: f64) -> Result<[f64; 2], CohesiveError> {
    project_tangent_disk_norm(input, capacity).map(|p| p.projected)
}

/// Return the projection and the norm of the original trial effort. The
/// derivative of a sliding projection needs that same norm, even when the
/// projected effort vanishes at zero capacity.
///
/// # Errors
/// Refuses a non-finite norm or a negative or non-finite capacity.
pub fn project_tangent_disk_norm(
    input: [f64; 2],
    capacity: f64,
) -> Result<TangentDiskProjection, CohesiveError> {
    let length = fs_math::eft::hypot(input[0], input[1]);
    if !length.is_finite() || !capacity.is_finite() || capacity < 0.0 {
        return Err(CohesiveError::Invalid(
            "finite tangent effort and nonnegative Coulomb capacity required",
        ));
    }
    let projected = if length > capacity {
        input.map(|value| capacity * (value / length))
    } else {
        input
    };
    Ok(TangentDiskProjection {
        projected,
        input_norm: length,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tangent_disk_returns_the_trial_norm_on_both_sides_of_the_boundary() {
        let input = [3.0, -4.0];
        for (capacity, expected) in [
            (0.0, [0.0, -0.0]),
            (2.5, [1.5, -2.0]),
            (5.0, input),
            (6.0, input),
        ] {
            let res = project_tangent_disk_norm(input, capacity).unwrap();
            assert_eq!(res.input_norm, 5.0);
            assert_eq!(res.projected.map(f64::to_bits), expected.map(f64::to_bits));
            assert_eq!(project_tangent_disk(input, capacity).unwrap(), expected);
        }
        assert!(project_tangent_disk_norm([f64::MAX; 2], 1.0).is_err());
        for capacity in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(project_tangent_disk_norm(input, capacity).is_err());
        }
    }
}
