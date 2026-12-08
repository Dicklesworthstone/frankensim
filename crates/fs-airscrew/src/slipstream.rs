//! Fixed-geometry axial disk wash for ordinary signal/field connections.
//!
//! This generalizes the declared straight, finite-window actuator-disk field
//! used by `fs-flyer`: each disk supplies its own radius, center, thrust axis
//! and axial support. Radial overlap is measured in the actual disk plane.
//! The axial factor is `1 - x / hypot(x, 1)`, where `x` is displacement along
//! the positive thrust axis divided by radius. It multiplies disk induction
//! `v_i`, not far-wake induction `2 v_i`.
//!
//! Returned vectors are additions to **material velocity relative to air**,
//! in the same frame as the supplied geometry. Thus positive induction adds
//! along the thrust axis; the air's own velocity increment has the opposite
//! sign. No rigid-body frame rotation or center-of-gravity shift is inferred.
//!
//! [`incident_matrix`] prepares the linear map once for fixed geometry. A
//! composition can select each `RotorComponent::loads[2]` into a scalar input
//! of `fs_system::elements::AffineSignal`, using this matrix and zero bias,
//! then connect its vector output to `LiftingSurfaceComponent::incident`.
//! Each wing sample is its strip's first bound-vortex midpoint, with the same
//! frame and geometry origin as the disks. Neither physics crate depends on
//! the other, and the existing composition kernel owns evaluation and tangents.
//!
//! This is one-way prescribed wash: there is no receiver feedback, wake-energy
//! transfer account, contraction, swirl, skewed wake or blade-resolved field.
//! The support boundary is discontinuous in geometry. Fixed-geometry induction
//! derivatives are the matrix itself; shape derivatives are not supplied.
//! Dynamic `RotorComponent::loads[2]` reports endpoint induction, so connecting
//! it to a midpoint receiver does not establish second-order coupling in time.

#![deny(unsafe_code)]

use fs_math::det;

use crate::Refusal;

fn invalid(message: &str) -> Refusal {
    Refusal {
        code: "slipstream-invalid",
        message: message.into(),
        ranked_repairs: vec![
            "supply finite geometry, unit thrust axes, positive radii and axial extents, and nonempty sample/source lists".into(),
        ],
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    let xy = a[0] * b[0] + a[1] * b[1];
    xy + a[2] * b[2]
}

/// Admitted geometry of one straight axial slipstream in a caller-chosen frame.
///
/// The radial support is the disk's cylinder. `axial_extent_radii` declares
/// a symmetric finite window ahead of and behind the disk; it is a model
/// truncation, not a computed wake length. An extent of `2.0` selects the
/// current Flyer's finite-window law. Different rotors may have different
/// radii, extents and orientations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxialSlipstream {
    center_m: [f64; 3],
    thrust_axis: [f64; 3],
    radius_m: f64,
    axial_extent_radii: f64,
}

impl AxialSlipstream {
    /// Admit a disk without normalizing or otherwise changing its geometry.
    ///
    /// The thrust axis must have squared norm within `1e-12` of unity.
    /// Its sign is independent of blade handedness or the shaft-spin sign.
    ///
    /// # Errors
    /// `slipstream-invalid` for nonfinite geometry, a nonunit axis, or a
    /// nonpositive radius or axial extent.
    pub fn new(
        center_m: [f64; 3],
        thrust_axis: [f64; 3],
        radius_m: f64,
        axial_extent_radii: f64,
    ) -> Result<Self, Refusal> {
        if !center_m
            .iter()
            .chain(thrust_axis.iter())
            .all(|x| x.is_finite())
            || (dot(thrust_axis, thrust_axis) - 1.0).abs() > 1e-12
            || !radius_m.is_finite()
            || radius_m <= 0.0
            || !axial_extent_radii.is_finite()
            || axial_extent_radii <= 0.0
        {
            return Err(invalid("invalid axial slipstream geometry"));
        }
        Ok(Self {
            center_m,
            thrust_axis,
            radius_m,
            axial_extent_radii,
        })
    }

    /// Disk center in the sample coordinate frame [m].
    #[must_use]
    pub const fn center_m(&self) -> [f64; 3] {
        self.center_m
    }

    /// Positive-thrust unit direction in the sample coordinate frame.
    #[must_use]
    pub const fn thrust_axis(&self) -> [f64; 3] {
        self.thrust_axis
    }

    /// Disk radius [m].
    #[must_use]
    pub const fn radius_m(&self) -> f64 {
        self.radius_m
    }

    /// Declared axial half-length divided by disk radius.
    #[must_use]
    pub const fn axial_extent_radii(&self) -> f64 {
        self.axial_extent_radii
    }

    /// Scalar gain multiplying disk-induced velocity at one physical point.
    ///
    /// Positive axial distance is upstream. The gain is one at the disk,
    /// below one upstream and above one downstream, within the declared
    /// cylinder/window. Points exactly on either support boundary get zero.
    /// The upstream expression is rationalized to retain weak induction.
    ///
    /// # Errors
    /// `slipstream-invalid` for a nonfinite point or unrepresentable relative
    /// geometry. A refusal never substitutes a zero wash field.
    pub fn factor_at(&self, point_m: [f64; 3]) -> Result<f64, Refusal> {
        if !point_m.iter().all(|x| x.is_finite()) {
            return Err(invalid("slipstream sample must be finite"));
        }
        // Normalize before projection and norms so representable large/small
        // geometry is not lost by squaring distances in physical units.
        let relative: [f64; 3] =
            core::array::from_fn(|j| (point_m[j] - self.center_m[j]) / self.radius_m);
        if !relative.iter().all(|x| x.is_finite()) {
            return Err(invalid("slipstream relative geometry overflow"));
        }
        let axial = dot(relative, self.thrust_axis);
        let radial: [f64; 3] = core::array::from_fn(|j| relative[j] - axial * self.thrust_axis[j]);
        let radial_distance = det::hypot(det::hypot(radial[0], radial[1]), radial[2]);
        if !axial.is_finite() || !radial_distance.is_finite() {
            return Err(invalid("slipstream projected geometry overflow"));
        }
        if axial.abs() >= self.axial_extent_radii || radial_distance >= 1.0 {
            return Ok(0.0);
        }
        let inverse_length = 1.0 / det::hypot(axial, 1.0);
        let factor = if axial >= 0.0 {
            // 1 - x/sqrt(1+x^2) = 1/(sqrt(1+x^2)*(sqrt(1+x^2)+x)).
            // Scaled divisions also avoid overflowing the denominator.
            inverse_length * (inverse_length / (1.0 + axial * inverse_length))
        } else {
            1.0 - axial * inverse_length
        };
        Ok(factor)
    }
}

/// Prepare a row-major map from independent disk inductions to sample vectors.
///
/// There are `disks.len()` columns and `3 * samples_m.len()` rows. Rows
/// `3*s`, `3*s+1`, `3*s+2` are the x/y/z material-relative velocity at sample
/// `s`. Column `k` multiplies disk `k`'s induction in m/s. Overlapping disks
/// superpose in source order. No factor of two or thrust/torque lane enters
/// this map; the disk-plane induction already has its intended meaning.
///
/// This cold preparation allocates the coefficient matrix. Rebuild it when
/// relative disk/sample geometry changes. It adds no time integration or
/// separate physics owner to the runtime connection.
///
/// # Errors
/// `slipstream-invalid` for empty source/sample lists, overflowing dimensions,
/// or any invalid sample/relative geometry. No partial matrix is returned.
pub fn incident_matrix(
    disks: &[AxialSlipstream],
    samples_m: &[[f64; 3]],
) -> Result<Vec<f64>, Refusal> {
    if disks.is_empty() || samples_m.is_empty() {
        return Err(invalid("slipstream requires at least one disk and sample"));
    }
    let entries = samples_m
        .len()
        .checked_mul(3)
        .and_then(|rows| rows.checked_mul(disks.len()))
        .ok_or_else(|| invalid("slipstream matrix dimensions overflow"))?;
    let mut matrix = vec![0.0; entries];
    for (sample_index, &point) in samples_m.iter().enumerate() {
        for (disk_index, disk) in disks.iter().enumerate() {
            let factor = disk.factor_at(point)?;
            for axis in 0..3 {
                matrix[(3 * sample_index + axis) * disks.len() + disk_index] =
                    disk.thrust_axis[axis] * factor;
            }
        }
    }
    Ok(matrix)
}
