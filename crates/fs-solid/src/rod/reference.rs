//! Curved and nonuniform stress-free reference configurations for Cosserat rods.
//!
//! Extends the existing `fs-solid::rod` Lie-group kinematics (`fs_ga::So3`,
//! geodesic-midpoint relative strains) to arbitrary smooth/curved reference
//! centerlines and nonuniform material arc-length partitions without creating a
//! second rod owner.
//!
//! All segment strains on a curved reference subtract the reference strains
//! computed by the exact same `Kinematics::from_nodes` operator:
//! `Delta Gamma = s - s_0`, `Delta kappa = (phi - phi_0) / L_e`.
//! Unloaded curved rods therefore carry exact zero strain energy and zero
//! internal force, while remaining strictly invariant under arbitrary rigid
//! motions in `SE(3)`.

use crate::SolidError;
use crate::rod::derivatives::analytic::Kinematics;
use crate::rod::{RodSection, group_error};
use fs_ga::{Quat, So3, So3Tangent, Vec3};
use fs_math::det;

/// Maximum segment count admitted by the dynamic and curved-reference rod path.
///
/// Raised explicitly from [`crate::rod::MAX_MATERIAL_ROD_SEGMENTS`] (`64`) to
/// support high-resolution modal/benchmark convergence ladders while keeping
/// banded-LU memory and step latency bounded (≤ 3072 DOFs, half-bandwidth 11).
pub const MAX_DYNAMIC_ROD_SEGMENTS: usize = 512;

/// Tolerance for unit-quaternion admission on raw frames.
const CANONICAL_QUAT_UNIT_TOL: f64 = 1e-12;

/// Strict distance margin away from the `SO(3)` principal logarithm cut at π.
const LOG_CUT_MARGIN_RAD: f64 = 1e-8;

/// Validate a raw `[w, x, y, z]` quaternion as finite, unit-norm, and in the
/// canonical hemisphere (`w > 0`, or first nonzero component positive when
/// `w == 0`) before converting to `fs_ga::So3`.
///
/// Unlike `So3::try_from_quat`, this refuses a negative-hemisphere double-cover
/// representative instead of silently flipping its sign, so callers cannot mask
/// uncanonicalized frame streams.
///
/// # Errors
/// Returns [`SolidError::InvalidInput`] for non-finite, non-unit, or
/// non-canonical-sign quaternions.
pub fn admit_canonical_frame(quat_wxyz: [f64; 4]) -> Result<So3, SolidError> {
    let [w, x, y, z] = quat_wxyz;
    if !quat_wxyz.iter().all(|v| v.is_finite()) {
        return Err(SolidError::InvalidInput {
            what: "rod frame quaternion contains non-finite component".into(),
        });
    }
    let norm_sq = w * w + x * x + y * y + z * z;
    if !norm_sq.is_finite() || (norm_sq - 1.0).abs() > CANONICAL_QUAT_UNIT_TOL {
        return Err(SolidError::InvalidInput {
            what: format!(
                "rod frame quaternion is not unit norm (|q|^2 = {norm_sq:.6e})"
            ),
        });
    }
    let is_canonical = w > 0.0
        || (w == 0.0
            && (x > 0.0
                || (x == 0.0 && (y > 0.0 || (y == 0.0 && z > 0.0)))));
    if !is_canonical {
        return Err(SolidError::InvalidInput {
            what: "rod frame quaternion violates canonical hemisphere sign (w < 0)".into(),
        });
    }
    So3::try_from_quat(Quat::new(w, x, y, z)).map_err(group_error)
}

/// Validate that an existing [`So3`] frame retains finite, unit-norm, canonical
/// coordinates.
pub(crate) fn validate_so3_canonical(frame: So3) -> Result<(), SolidError> {
    let q = frame.as_quat();
    let _ = admit_canonical_frame([q.w, q.x, q.y, q.z])?;
    Ok(())
}

/// Explicit stress-free reference configuration for a Cosserat rod, supporting
/// curved 3-D centerlines and nonuniform material arc-length stations.
#[derive(Clone, Debug, PartialEq)]
pub struct RodReference {
    /// Strictly increasing material arc-length stations `s_0 < s_1 < ... < s_n` [m].
    pub s_m: Vec<f64>,
    /// Canonical body-to-world reference frames `R_a^0 ∈ SO(3)` at each node.
    pub frames: Vec<So3>,
    /// Reference centerline positions `r_a^0 ∈ R^3` [m] at each node.
    pub positions_m: Vec<[f64; 3]>,
}

/// Internal validated view of a [`RodReference`] with precomputed segment
/// lengths and intrinsic reference strain measures `(s_0, phi_0)`.
#[derive(Clone, Debug)]
pub(crate) struct ValidatedReference {
    pub(crate) segment_lengths_m: Vec<f64>,
    /// Per-segment `(s0, phi0)` where `s0 = M0^T (r0_{e+1} - r0_e) / L_e`
    /// and `phi0 = Log(R0_e^T R0_{e+1})`.
    pub(crate) ref_kinematics: Vec<([f64; 3], [f64; 3])>,
}

impl RodReference {
    /// Admit a general curved, possibly nonuniform stress-free reference
    /// configuration.
    ///
    /// # Errors
    /// Refuses empty/oversized segment counts (`0` or `> MAX_DYNAMIC_ROD_SEGMENTS`),
    /// non-monotone or poorly representable `s_m` stations, coincident nodes,
    /// chords exceeding their material interval, non-canonical frames, or
    /// adjacent reference rotations at or beyond the `SO(3)` cut at π.
    pub fn try_new(
        s_m: Vec<f64>,
        positions_m: Vec<[f64; 3]>,
        frames: Vec<So3>,
    ) -> Result<Self, SolidError> {
        let candidate = Self {
            s_m,
            frames,
            positions_m,
        };
        let _ = candidate.validate_with_cap(MAX_DYNAMIC_ROD_SEGMENTS)?;
        Ok(candidate)
    }

    /// Admit a reference configuration from raw `[w, x, y, z]` quaternions,
    /// rejecting any non-unit or negative-hemisphere frame before constructing
    /// `So3`.
    ///
    /// # Errors
    /// Propagates frame admission refusals from [`admit_canonical_frame`] and
    /// geometry validation refusals from [`Self::try_new`].
    pub fn try_from_quats(
        s_m: Vec<f64>,
        positions_m: Vec<[f64; 3]>,
        quats_wxyz: &[[f64; 4]],
    ) -> Result<Self, SolidError> {
        let mut frames = Vec::with_capacity(quats_wxyz.len());
        for &q in quats_wxyz {
            frames.push(admit_canonical_frame(q)?);
        }
        Self::try_new(s_m, positions_m, frames)
    }

    /// Construct a uniform straight reference rod along `+x` with identity
    /// material frames.
    ///
    /// # Errors
    /// Refuses non-positive/non-finite length or segment counts outside
    /// `1..=MAX_DYNAMIC_ROD_SEGMENTS`.
    #[allow(clippy::cast_precision_loss)]
    pub fn try_straight(length_m: f64, segments: usize) -> Result<Self, SolidError> {
        if !length_m.is_finite()
            || length_m <= 0.0
            || segments == 0
            || segments > MAX_DYNAMIC_ROD_SEGMENTS
        {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "rod reference requires finite positive length and 1..={MAX_DYNAMIC_ROD_SEGMENTS} segments"
                ),
            });
        }
        let l0 = length_m / segments as f64;
        let s_m = (0..=segments).map(|i| i as f64 * l0).collect();
        let positions_m = (0..=segments).map(|i| [i as f64 * l0, 0.0, 0.0]).collect();
        let frames = vec![So3::identity(); segments + 1];
        Self::try_new(s_m, positions_m, frames)
    }

    /// Construct a nonuniform straight reference rod along `+x` from explicit
    /// positive segment lengths.
    ///
    /// # Errors
    /// Refuses empty/oversized segment lists or non-positive/unrepresentable
    /// lengths.
    pub fn try_straight_nonuniform(segment_lengths_m: &[f64]) -> Result<Self, SolidError> {
        if segment_lengths_m.is_empty() || segment_lengths_m.len() > MAX_DYNAMIC_ROD_SEGMENTS {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "nonuniform rod reference requires 1..={MAX_DYNAMIC_ROD_SEGMENTS} segments"
                ),
            });
        }
        let mut s_m = Vec::with_capacity(segment_lengths_m.len() + 1);
        let mut positions_m = Vec::with_capacity(segment_lengths_m.len() + 1);
        s_m.push(0.0);
        positions_m.push([0.0, 0.0, 0.0]);
        let mut acc = 0.0;
        for &l in segment_lengths_m {
            if !l.is_finite() || l <= 0.0 {
                return Err(SolidError::InvalidInput {
                    what: "rod reference segment length must be finite and positive".into(),
                });
            }
            acc += l;
            s_m.push(acc);
            positions_m.push([acc, 0.0, 0.0]);
        }
        let frames = vec![So3::identity(); s_m.len()];
        Self::try_new(s_m, positions_m, frames)
    }

    /// Construct a circular-arc reference rod in the `X-Y` plane of radius
    /// `radius_m` and total sweep `sweep_angle_rad`:
    ///
    /// - `r_0(theta) = [R (1 - cos theta), R sin theta, 0]` for `theta in [0, sweep_angle_rad]`
    /// - Body axis `e_1` = unit tangent `[sin theta, cos theta, 0]`
    /// - Body axis `e_2` = outward normal `[-cos theta, sin theta, 0]`
    /// - Body axis `e_3` = out-of-plane binormal `[0, 0, 1]`
    ///
    /// At `theta = 0` (root), the rod starts at the origin tangent to `+Y`,
    /// matching the Bathe & Bolourchi (1979) / Simo & Vu-Quoc (1986) Example 7.5
    /// 45-degree cantilever bend convention.
    ///
    /// # Errors
    /// Refuses non-positive radius/angle, oversized segment count, or per-segment
    /// angle `>= pi - 1e-8`.
    #[allow(clippy::cast_precision_loss)]
    pub fn try_circular_arc(
        radius_m: f64,
        sweep_angle_rad: f64,
        segments: usize,
    ) -> Result<Self, SolidError> {
        if !radius_m.is_finite()
            || radius_m <= 0.0
            || !sweep_angle_rad.is_finite()
            || sweep_angle_rad <= 0.0
            || segments == 0
            || segments > MAX_DYNAMIC_ROD_SEGMENTS
        {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "circular arc rod requires finite positive radius/angle and 1..={MAX_DYNAMIC_ROD_SEGMENTS} segments"
                ),
            });
        }
        let mut s_m = Vec::with_capacity(segments + 1);
        let mut positions_m = Vec::with_capacity(segments + 1);
        let mut frames = Vec::with_capacity(segments + 1);
        for a in 0..=segments {
            let theta = (a as f64 / segments as f64) * sweep_angle_rad;
            let (sin_t, cos_t) = det::no_fma::sin_cos(theta);
            s_m.push(radius_m * theta);
            positions_m.push([radius_m * (1.0 - cos_t), radius_m * sin_t, 0.0]);
            let rot_z = core::f64::consts::FRAC_PI_2 - theta;
            let frame = So3::exp(So3Tangent::new(Vec3::new(0.0, 0.0, rot_z)))
                .map_err(group_error)?;
            frames.push(frame);
        }
        Self::try_new(s_m, positions_m, frames)
    }

    /// Construct a 3-D right-handed helical reference rod of cylinder radius
    /// `radius_m`, axial pitch `pitch_m` per turn, and `turns` full turns,
    /// using the exact Frenet-Serret material frame along the helix.
    ///
    /// # Errors
    /// Refuses invalid dimensions, oversized segment counts, or segment rotation
    /// increments at/above π.
    #[allow(clippy::cast_precision_loss)]
    pub fn try_helix(
        radius_m: f64,
        pitch_m: f64,
        turns: f64,
        segments: usize,
    ) -> Result<Self, SolidError> {
        if !radius_m.is_finite()
            || radius_m <= 0.0
            || !pitch_m.is_finite()
            || pitch_m <= 0.0
            || !turns.is_finite()
            || turns <= 0.0
            || segments == 0
            || segments > MAX_DYNAMIC_ROD_SEGMENTS
        {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "helical rod requires finite positive radius/pitch/turns and 1..={MAX_DYNAMIC_ROD_SEGMENTS} segments"
                ),
            });
        }
        let b = pitch_m / core::f64::consts::TAU;
        let speed = det::hypot(radius_m, b);
        let total_theta = core::f64::consts::TAU * turns;
        let mut s_m = Vec::with_capacity(segments + 1);
        let mut positions_m = Vec::with_capacity(segments + 1);
        let mut frames = Vec::with_capacity(segments + 1);
        for a in 0..=segments {
            let theta = (a as f64 / segments as f64) * total_theta;
            let (sin_t, cos_t) = det::no_fma::sin_cos(theta);
            s_m.push(speed * theta);
            positions_m.push([radius_m * cos_t, radius_m * sin_t, b * theta]);
            // Unit tangent e1, inward principal normal e2, binormal e3 = e1 x e2.
            let e1 = [(-radius_m * sin_t) / speed, (radius_m * cos_t) / speed, b / speed];
            let e2 = [-cos_t, -sin_t, 0.0];
            let e3 = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let quat = rotation_columns_to_canonical_so3(e1, e2, e3)?;
            frames.push(quat);
        }
        Self::try_new(s_m, positions_m, frames)
    }

    /// Number of discrete rod segments (`node_count() - 1`).
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.s_m.len().saturating_sub(1)
    }

    /// Number of discrete rod nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.s_m.len()
    }

    /// Total material reference arc length `s_n - s_0` [m].
    #[must_use]
    pub fn total_length_m(&self) -> f64 {
        match (self.s_m.first(), self.s_m.last()) {
            (Some(&first), Some(&last)) => last - first,
            _ => 0.0,
        }
    }

    /// Segment material lengths `[s_1 - s_0, ..., s_n - s_{n-1}]` [m].
    #[must_use]
    pub fn segment_lengths_m(&self) -> Vec<f64> {
        self.s_m.windows(2).map(|w| w[1] - w[0]).collect()
    }

    /// Validate geometry, canonical frames, and segment cap, returning
    /// precomputed segment lengths and intrinsic reference strain kinematics.
    pub(crate) fn validate_with_cap(
        &self,
        max_segments: usize,
    ) -> Result<ValidatedReference, SolidError> {
        let effective_cap = max_segments.min(MAX_DYNAMIC_ROD_SEGMENTS);
        let nodes = self.s_m.len();
        if nodes < 2
            || self.positions_m.len() != nodes
            || self.frames.len() != nodes
        {
            return Err(SolidError::InvalidInput {
                what: "rod reference requires matching s_m, positions_m, and frames for at least 2 nodes".into(),
            });
        }
        let segments = nodes - 1;
        if segments > effective_cap {
            return Err(SolidError::InvalidInput {
                what: format!(
                    "rod reference segment count {segments} exceeds admitted cap {effective_cap}"
                ),
            });
        }
        if self.s_m.iter().any(|v| !v.is_finite())
            || self.positions_m.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(SolidError::InvalidInput {
                what: "rod reference contains non-finite coordinates".into(),
            });
        }
        for &frame in &self.frames {
            validate_so3_canonical(frame)?;
        }
        let mut segment_lengths_m = Vec::with_capacity(segments);
        let mut ref_kinematics = Vec::with_capacity(segments);
        for seg in 0..segments {
            let l0 = self.s_m[seg + 1] - self.s_m[seg];
            if !l0.is_finite() || l0 <= 0.0 {
                return Err(SolidError::InvalidInput {
                    what: format!("rod reference segment {seg} has non-positive material length"),
                });
            }
            let chord = [
                self.positions_m[seg + 1][0] - self.positions_m[seg][0],
                self.positions_m[seg + 1][1] - self.positions_m[seg][1],
                self.positions_m[seg + 1][2] - self.positions_m[seg][2],
            ];
            let chord_len = det::hypot(det::hypot(chord[0], chord[1]), chord[2]);
            if !chord_len.is_finite() || chord_len <= 0.0 {
                return Err(SolidError::InvalidInput {
                    what: format!("rod reference segment {seg} has coincident endpoints"),
                });
            }
            if chord_len - l0 > 64.0 * f64::EPSILON * l0 {
                return Err(SolidError::InvalidInput {
                    what: format!(
                        "rod reference segment {seg} chord ({chord_len:.6e}) exceeds material length ({l0:.6e})"
                    ),
                });
            }
            let kin = Kinematics::from_nodes(&self.positions_m, &self.frames, l0, seg)?;
            let (g0, k0) = kin.strains();
            let s0 = [g0[0] + 1.0, g0[1], g0[2]];
            let phi0 = [k0[0] * l0, k0[1] * l0, k0[2] * l0];
            let angle = det::hypot(det::hypot(phi0[0], phi0[1]), phi0[2]);
            if !angle.is_finite() || angle >= core::f64::consts::PI - LOG_CUT_MARGIN_RAD {
                return Err(SolidError::InvalidInput {
                    what: format!(
                        "rod reference segment {seg} relative rotation ({angle:.6e} rad) is on or beyond the SO(3) log cut"
                    ),
                });
            }
            segment_lengths_m.push(l0);
            ref_kinematics.push((s0, phi0));
        }
        Ok(ValidatedReference {
            segment_lengths_m,
            ref_kinematics,
        })
    }

    /// Relative axial/shear and bending/torsion strains `(Delta Gamma, Delta kappa)`
    /// for segment `seg` measured relative to this stress-free reference.
    ///
    /// # Errors
    /// Refuses invalid lengths, non-canonical frames, or segments near the
    /// `SO(3)` cut.
    pub fn relative_strains(
        &self,
        positions_m: &[[f64; 3]],
        frames: &[So3],
        seg: usize,
    ) -> Result<([f64; 3], [f64; 3]), SolidError> {
        let valid = self.validate_with_cap(MAX_DYNAMIC_ROD_SEGMENTS)?;
        relative_strains_validated(&valid, positions_m, frames, seg)
    }

    /// Total elastic strain energy [J] of `(positions_m, frames)` relative to
    /// this curved/nonuniform reference configuration.
    ///
    /// # Errors
    /// Propagates reference or kinematic validation errors.
    pub fn strain_energy(
        &self,
        positions_m: &[[f64; 3]],
        frames: &[So3],
        sections: &[RodSection],
    ) -> Result<f64, SolidError> {
        let valid = self.validate_with_cap(MAX_DYNAMIC_ROD_SEGMENTS)?;
        strain_energy_validated(&valid, positions_m, frames, sections)
    }
}

pub(crate) fn relative_strains_validated(
    valid: &ValidatedReference,
    positions_m: &[[f64; 3]],
    frames: &[So3],
    seg: usize,
) -> Result<([f64; 3], [f64; 3]), SolidError> {
    if seg >= valid.segment_lengths_m.len()
        || positions_m.len() != valid.segment_lengths_m.len() + 1
        || frames.len() != positions_m.len()
    {
        return Err(SolidError::InvalidInput {
            what: "rod configuration length does not match reference geometry".into(),
        });
    }
    let l0 = valid.segment_lengths_m[seg];
    let (s0, phi0) = valid.ref_kinematics[seg];
    let kin = Kinematics::from_nodes(positions_m, frames, l0, seg)?;
    let (g_cur, k_cur) = kin.strains();
    let s_cur = [g_cur[0] + 1.0, g_cur[1], g_cur[2]];
    let dg = [s_cur[0] - s0[0], s_cur[1] - s0[1], s_cur[2] - s0[2]];
    let dk = [
        k_cur[0] - phi0[0] / l0,
        k_cur[1] - phi0[1] / l0,
        k_cur[2] - phi0[2] / l0,
    ];
    Ok((dg, dk))
}

pub(crate) fn strain_energy_validated(
    valid: &ValidatedReference,
    positions_m: &[[f64; 3]],
    frames: &[So3],
    sections: &[RodSection],
) -> Result<f64, SolidError> {
    let segs = valid.segment_lengths_m.len();
    if sections.len() != segs {
        return Err(SolidError::InvalidInput {
            what: "rod section count does not match reference segment count".into(),
        });
    }
    let mut energy = 0.0;
    for seg in 0..segs {
        let (dg, dk) = relative_strains_validated(valid, positions_m, frames, seg)?;
        energy += 0.5
            * valid.segment_lengths_m[seg]
            * sections[seg].twice_energy_per_length(dg, dk);
    }
    if !energy.is_finite() {
        return Err(SolidError::InvalidInput {
            what: "rod strain energy is not finite".into(),
        });
    }
    Ok(energy)
}

/// Convert three orthonormal right-handed column vectors `[e1, e2, e3]` of a
/// rotation matrix `R` into a canonical `So3` via Shepperd's method.
fn rotation_columns_to_canonical_so3(
    e1: [f64; 3],
    e2: [f64; 3],
    e3: [f64; 3],
) -> Result<So3, SolidError> {
    let r00 = e1[0];
    let r10 = e1[1];
    let r20 = e1[2];
    let r01 = e2[0];
    let r11 = e2[1];
    let r21 = e2[2];
    let r02 = e3[0];
    let r12 = e3[1];
    let r22 = e3[2];
    let trace = r00 + r11 + r22;
    let (w, x, y, z) = if trace > 0.0 {
        let s = 2.0 * det::sqrt(trace + 1.0);
        (0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s)
    } else if r00 > r11 && r00 > r22 {
        let s = 2.0 * det::sqrt(1.0 + r00 - r11 - r22);
        ((r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s)
    } else if r11 > r22 {
        let s = 2.0 * det::sqrt(1.0 + r11 - r00 - r22);
        ((r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s)
    } else {
        let s = 2.0 * det::sqrt(1.0 + r22 - r00 - r11);
        ((r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s)
    };
    So3::try_from_quat(Quat::new(w, x, y, z)).map_err(group_error)
}
