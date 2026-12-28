//! FS-K3 per-unit-length impedance of nonmagnetic round conductors
//! (B-W1-LINE-01). This landing holds the kernels: partial inductances of
//! straight conductor segments and the skin-effect internal impedance,
//! assembled into the `k x k` series impedance matrix that
//! [`crate::ElementKind::Series`] stamps.
//!
//! **Partial inductance.** Every segment is a straight round conductor whose
//! current is uniform along it. The external field is computed with the
//! current on the conductor's surface. Interactions use Neumann's formula for
//! two straight parallel filaments (Grover 1946, *Inductance Calculations*,
//! ch. 5; Ruehli 1972), evaluated at the geometric mean distance (GMD) of the
//! two current sheets:
//! - two parallel conductors whose axes are `d >= r_a + r_b` apart: `d`, the
//!   exact GMD of two non-overlapping circles;
//! - a conductor with itself, and coaxial pieces (one run split into
//!   segments): `max(r_a, r_b)`, the exact GMD of two coaxial circles.
//!
//! The GMD substitution is exact in the logarithmic term and leaves an
//! `O(r/l)` end correction. Because every pair uses the same kernel, and
//! Neumann's double integral is bilinear in the current paths, splitting a
//! run into pieces with every pair coupled gives the same total as the
//! whole run, to round-off. Perpendicular segments have zero mutual partial
//! inductance (`dl . dl' = 0`). Any other angle is refused as
//! `unsupported_configuration(segment_angle)`, never approximated.
//!
//! **Internal impedance.** A round solid conductor of radius `a` and
//! resistivity `rho` has internal impedance per metre
//! `Z_int = R_dc / F(a sqrt(w mu0 / rho))`, with `R_dc = rho / (pi a^2)` and
//! `F(rv) = 2 J1(zeta) / (zeta J0(zeta))`, `zeta = rv sqrt(-i)`: the exact
//! Bessel solution of the diffusion equation under `exp(+j w t)`. `F` is
//! `fs_phs::zwikker_kosten_f`, the same certified function as the
//! viscothermal tube wall. It gives `R_ac / R_dc = 1 + rv^4 / 192 + ...` and
//! internal inductance `mu0 / (8 pi)` at low frequency, and
//! `a / (2 delta) + 1/4 + ...` at high frequency.
//!
//! **Proximity effect.** The kernels above are skin-only. A bundle segment
//! adds the reaction of its conductors on each other where the caller asks
//! for it ([`ProximityModel`], [`segment_impedance_with`]).
//!
//! **Units.** SI throughout: metres, ohm metres, hertz, henries, ohms.

use core::fmt;
use fs_math::c64::C64;
use fs_math::det;

mod bundle;
mod proximity;

pub use bundle::{
    AC_RESISTANCE_SKIN_AND_PROXIMITY, AC_RESISTANCE_SKIN_ONLY, BundleConductor, GmdValidity,
    IDLE_CURRENT_ROUNDINGS, INTER_SEGMENT_COUPLING_NOT_STAMPED, Label, PROXIMITY_MULTIPOLE,
    PROXIMITY_NOT_MODELLED, ProximityEffect, ProximityModel, REMOTE_RETURN_BOUND_RESISTIVE_ONLY,
    SegmentImpedance, Stranding, bundle_current_imbalance, cradled_positions, flat_positions,
    gmd_validity, remote_return_bound, segment_impedance, segment_impedance_with, touching_pitch,
    triplexed_positions,
};
pub use proximity::{MAX_PROXIMITY_ARGUMENT, MAX_PROXIMITY_CONDUCTORS, MAX_PROXIMITY_ORDER};

/// Magnetic constant used by FS-K3 [H/m]: the classical `4 pi x 1e-7`, as
/// fs-em uses. The 2019 SI value differs by 5.5e-10 relative.
pub const MU_0_H_PER_M: f64 = 4.0e-7 * core::f64::consts::PI;

/// `mu0 / (4 pi)` [H/m], exactly `1e-7` for the classical constant.
const MU_0_OVER_4PI: f64 = 1.0e-7;

/// Two segments are parallel when the sine of the angle between them is at
/// most this, and perpendicular when the cosine is at most this.
pub const ANGLE_TOLERANCE: f64 = 1e-12;

/// Largest number of segments in one matrix.
pub const MAX_LINE_SEGMENTS: usize = 1024;

/// A straight filament from `start` to `end` [m]. Positive current flows
/// from `start` to `end`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Filament {
    /// Start point [m].
    pub start: [f64; 3],
    /// End point [m].
    pub end: [f64; 3],
}

impl Filament {
    /// Length [m].
    #[must_use]
    pub fn length(&self) -> f64 {
        norm(sub(self.end, self.start))
    }
}

/// A straight round conductor segment: its axis and its radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundSegment {
    /// Axis, start to end; positive current flows start to end.
    pub axis: Filament,
    /// Conductor radius [m].
    pub radius_m: f64,
}

/// Typed refusal of the FS-K3 kernels.
#[derive(Debug, Clone, PartialEq)]
pub enum LineError {
    /// A non-finite input.
    NonFinite {
        /// Field name.
        field: &'static str,
        /// Segment index, when one segment is the cause.
        segment: Option<usize>,
    },
    /// An input that must be positive is not.
    NotPositive {
        /// Field name.
        field: &'static str,
        /// Segment index, when one segment is the cause.
        segment: Option<usize>,
        /// Rejected value.
        value: f64,
    },
    /// Two input lists of different lengths.
    ShapeMismatch {
        /// What was compared.
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Length found.
        found: usize,
    },
    /// A geometry these kernels do not compute (FE vocabulary:
    /// `unsupported_configuration(what)`). Refused, never approximated.
    UnsupportedConfiguration {
        /// `"segment_angle"` (neither parallel nor perpendicular) or
        /// `"axis_offset_below_radii"` (parallel axes closer than the sum
        /// of the radii, without axial overlap).
        what: &'static str,
        /// The two segments.
        segments: (usize, usize),
    },
    /// Two segments occupy the same space: coaxial with overlapping extents,
    /// or parallel side by side closer than the sum of their radii.
    IntersectingConductors {
        /// The two segments.
        segments: (usize, usize),
    },
    /// The skin-effect argument `a sqrt(w mu0 / rho)` is outside the
    /// tested range of the Bessel ratio, `[1e-6, 1e6]`.
    SkinOutsideRange {
        /// Segment index.
        segment: usize,
        /// The argument.
        rv: f64,
    },
    /// The skin-effect argument of a conductor is beyond
    /// [`MAX_PROXIMITY_ARGUMENT`].
    ProximityOutsideRange {
        /// Conductor index.
        segment: usize,
        /// The argument.
        rv: f64,
    },
    /// The proximity effect still changed at the largest order: bare
    /// conductors that touch or nearly touch.
    ProximityNotResolved {
        /// The largest order taken.
        order: usize,
        /// The impedance's last change, relative to the DC resistances.
        change: f64,
    },
    /// More segments than [`MAX_LINE_SEGMENTS`], or, for the proximity
    /// effect, more conductors than [`MAX_PROXIMITY_CONDUCTORS`].
    TooMany {
        /// Segments given.
        count: usize,
        /// Cap.
        limit: usize,
    },
    /// A stranding statement no conductor can have: `what` is
    /// `"area_exceeds_outer_circle"` or `"gmr_factor_above_one"`.
    InvalidStranding {
        /// Conductor index.
        segment: usize,
        /// Which bound is broken.
        what: &'static str,
    },
    /// An arrangement helper's geometry cannot be built (FE vocabulary:
    /// `unsupported_configuration(what)`), for example
    /// `"cradled_does_not_fit"`.
    UnsupportedArrangement {
        /// Which arrangement and why.
        what: &'static str,
    },
}

impl fmt::Display for LineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at = |segment: &Option<usize>| match segment {
            Some(index) => format!(" of segment {index}"),
            None => String::new(),
        };
        match self {
            Self::NonFinite { field, segment } => {
                write!(f, "{field}{} is not finite", at(segment))
            }
            Self::NotPositive {
                field,
                segment,
                value,
            } => write!(f, "{field}{} must be positive, got {value}", at(segment)),
            Self::ShapeMismatch {
                what,
                expected,
                found,
            } => write!(f, "{what}: expected {expected} entries, found {found}"),
            Self::UnsupportedConfiguration { what, segments } => write!(
                f,
                "unsupported_configuration({what}) between segments {} and {}",
                segments.0, segments.1
            ),
            Self::IntersectingConductors { segments } => write!(
                f,
                "segments {} and {} occupy the same space",
                segments.0, segments.1
            ),
            Self::SkinOutsideRange { segment, rv } => write!(
                f,
                "skin-effect argument {rv} of segment {segment} is outside the tested Bessel range [1e-6, 1e6]"
            ),
            Self::ProximityOutsideRange { segment, rv } => write!(
                f,
                "skin-effect argument {rv} of segment {segment} is beyond {MAX_PROXIMITY_ARGUMENT}, the largest for which the proximity effect is computed"
            ),
            Self::ProximityNotResolved { order, change } => write!(
                f,
                "the proximity effect still changes by {change} of the DC resistance at order {order}: conductors touch or nearly touch"
            ),
            Self::TooMany { count, limit } => {
                write!(f, "{count} segments exceeds the cap of {limit}")
            }
            Self::InvalidStranding { segment, what } => {
                write!(f, "stranding of conductor {segment}: {what}")
            }
            Self::UnsupportedArrangement { what } => {
                write!(f, "unsupported_configuration({what})")
            }
        }
    }
}

impl core::error::Error for LineError {}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    det::sqrt(dot(a, a))
}

fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

/// Neumann's formula for two parallel filaments `d > 0` apart, with axial
/// extents `[a0, a1]` and `[b0, b1]` on a common coordinate, both oriented
/// along it [H]:
/// `mu0/(4 pi) [G(a1 - b0) + G(a0 - b1) - G(a1 - b1) - G(a0 - b0)]`,
/// `G(x) = |x| asinh(|x| / d) - sqrt(x^2 + d^2)`.
fn parallel_kernel(a0: f64, a1: f64, b0: f64, b1: f64, d: f64) -> f64 {
    let g = |x: f64| {
        let ax = x.abs();
        let h = det::hypot(ax, d);
        ax * det::ln((ax + h) / d) - h
    };
    MU_0_OVER_4PI * (g(a1 - b0) + g(a0 - b1) - g(a1 - b1) - g(a0 - b0))
}

fn check_segment(segment: &RoundSegment, index: usize) -> Result<f64, LineError> {
    let points = segment.axis.start.iter().chain(&segment.axis.end);
    if !points.copied().all(f64::is_finite) {
        return Err(LineError::NonFinite {
            field: "axis",
            segment: Some(index),
        });
    }
    let positive = |field: &'static str, value: f64| {
        if !value.is_finite() {
            Err(LineError::NonFinite {
                field,
                segment: Some(index),
            })
        } else if value <= 0.0 {
            Err(LineError::NotPositive {
                field,
                segment: Some(index),
                value,
            })
        } else {
            Ok(value)
        }
    };
    positive("radius_m", segment.radius_m)?;
    positive("length", segment.axis.length())
}

fn self_inductance(length: f64, radius: f64) -> f64 {
    parallel_kernel(0.0, length, 0.0, length, radius)
}

/// External partial self inductance [H] of a straight round conductor of
/// `length_m` and `radius_m`, current on its surface:
/// `mu0/(2 pi) [l asinh(l/r) - sqrt(l^2 + r^2) + r]`. The internal part is
/// in [`internal_impedance_per_metre`].
///
/// # Errors
/// [`LineError::NonFinite`] or [`LineError::NotPositive`] for either input.
pub fn partial_self_inductance(length_m: f64, radius_m: f64) -> Result<f64, LineError> {
    for (field, value) in [("length_m", length_m), ("radius_m", radius_m)] {
        if !value.is_finite() {
            return Err(LineError::NonFinite {
                field,
                segment: None,
            });
        }
        if value <= 0.0 {
            return Err(LineError::NotPositive {
                field,
                segment: None,
                value,
            });
        }
    }
    Ok(self_inductance(length_m, radius_m))
}

fn mutual_inductance(
    a: &RoundSegment,
    b: &RoundSegment,
    indices: (usize, usize),
) -> Result<f64, LineError> {
    let la = a.axis.length();
    let lb = b.axis.length();
    let ua = scale(sub(a.axis.end, a.axis.start), 1.0 / la);
    let ub = scale(sub(b.axis.end, b.axis.start), 1.0 / lb);
    let cosine = dot(ua, ub);
    if norm(cross(ua, ub)) > ANGLE_TOLERANCE {
        return if cosine.abs() <= ANGLE_TOLERANCE {
            Ok(0.0)
        } else {
            Err(LineError::UnsupportedConfiguration {
                what: "segment_angle",
                segments: indices,
            })
        };
    }
    let offset = sub(b.axis.start, a.axis.start);
    let along = dot(offset, ua);
    let distance = norm(sub(offset, scale(ua, along)));
    let (mut b0, mut b1) = (along, dot(sub(b.axis.end, a.axis.start), ua));
    let sign = if cosine > 0.0 {
        1.0
    } else {
        core::mem::swap(&mut b0, &mut b1);
        -1.0
    };
    let overlap = la.min(b1) - b0.max(0.0);
    let overlapping = overlap > 1e-12 * la.max(lb);
    let gmd = if distance <= 1e-9 * a.radius_m.max(b.radius_m) {
        if overlapping {
            return Err(LineError::IntersectingConductors { segments: indices });
        }
        a.radius_m.max(b.radius_m)
    } else if distance < a.radius_m + b.radius_m {
        return Err(if overlapping {
            LineError::IntersectingConductors { segments: indices }
        } else {
            LineError::UnsupportedConfiguration {
                what: "axis_offset_below_radii",
                segments: indices,
            }
        });
    } else {
        distance
    };
    Ok(sign * parallel_kernel(0.0, la, b0, b1, gmd))
}

/// Partial mutual inductance [H] between two straight round conductor
/// segments, signed by their orientations (negative when antiparallel).
///
/// # Errors
/// Invalid geometry ([`LineError::NonFinite`], [`LineError::NotPositive`]),
/// [`LineError::UnsupportedConfiguration`] for an angle that is neither
/// parallel nor perpendicular or parallel axes closer than the radii, and
/// [`LineError::IntersectingConductors`].
pub fn partial_mutual_inductance(a: &RoundSegment, b: &RoundSegment) -> Result<f64, LineError> {
    check_segment(a, 0)?;
    check_segment(b, 1)?;
    mutual_inductance(a, b, (0, 1))
}

/// The `k x k` partial inductance matrix [H] of `segments`, row-major:
/// external self inductances on the diagonal, signed mutuals off it. It is
/// exactly symmetric.
///
/// # Errors
/// As [`partial_mutual_inductance`] for any pair, with the pair's indices,
/// and [`LineError::TooMany`].
pub fn partial_inductance_matrix(segments: &[RoundSegment]) -> Result<Vec<f64>, LineError> {
    let k = segments.len();
    if k > MAX_LINE_SEGMENTS {
        return Err(LineError::TooMany {
            count: k,
            limit: MAX_LINE_SEGMENTS,
        });
    }
    let lengths = segments
        .iter()
        .enumerate()
        .map(|(index, segment)| check_segment(segment, index))
        .collect::<Result<Vec<f64>, LineError>>()?;
    let mut matrix = vec![0.0; k * k];
    for i in 0..k {
        matrix[i * k + i] = self_inductance(lengths[i], segments[i].radius_m);
        for j in i + 1..k {
            let m = mutual_inductance(&segments[i], &segments[j], (i, j))?;
            matrix[i * k + j] = m;
            matrix[j * k + i] = m;
        }
    }
    Ok(matrix)
}

fn internal_impedance(
    radius_m: f64,
    resistivity_ohm_m: f64,
    omega: f64,
    segment: usize,
) -> Result<C64, LineError> {
    let dc = resistivity_ohm_m / (core::f64::consts::PI * radius_m * radius_m);
    let rv = radius_m * det::sqrt(omega * MU_0_H_PER_M / resistivity_ohm_m);
    let f =
        fs_phs::zwikker_kosten_f(rv).map_err(|_| LineError::SkinOutsideRange { segment, rv })?;
    Ok(C64::from_re(dc) / f)
}

fn check_positive(
    field: &'static str,
    value: f64,
    segment: Option<usize>,
) -> Result<(), LineError> {
    if !value.is_finite() {
        Err(LineError::NonFinite { field, segment })
    } else if value <= 0.0 {
        Err(LineError::NotPositive {
            field,
            segment,
            value,
        })
    } else {
        Ok(())
    }
}

/// Internal impedance per metre [ohm/m] of a round solid nonmagnetic
/// conductor at `frequency_hz`: `R_dc / F(a sqrt(w mu0 / rho))` (module
/// docs). Its real part is the skin-effect AC resistance and its imaginary
/// part `w` times the internal inductance.
///
/// # Errors
/// [`LineError::NonFinite`] or [`LineError::NotPositive`] for any input, and
/// [`LineError::SkinOutsideRange`] (segment 0) outside the tested range.
pub fn internal_impedance_per_metre(
    radius_m: f64,
    resistivity_ohm_m: f64,
    frequency_hz: f64,
) -> Result<C64, LineError> {
    check_positive("radius_m", radius_m, None)?;
    check_positive("resistivity_ohm_m", resistivity_ohm_m, None)?;
    check_positive("frequency_hz", frequency_hz, None)?;
    let omega = 2.0 * core::f64::consts::PI * frequency_hz;
    internal_impedance(radius_m, resistivity_ohm_m, omega, 0)
}

/// The `k x k` series impedance matrix [ohm] of `segments` at
/// `frequency_hz`, row-major, for [`crate::ElementKind::Series`]:
/// `Z = j w L + diag(l_i Z_int,i)`, with `L` from
/// [`partial_inductance_matrix`] and each segment's internal impedance from
/// its resistivity at the segment's temperature.
///
/// # Errors
/// As [`partial_inductance_matrix`] and [`internal_impedance_per_metre`],
/// and [`LineError::ShapeMismatch`] when `resistivity_ohm_m` does not have
/// one entry per segment.
pub fn series_impedance_matrix(
    segments: &[RoundSegment],
    resistivity_ohm_m: &[f64],
    frequency_hz: f64,
) -> Result<Vec<C64>, LineError> {
    if resistivity_ohm_m.len() != segments.len() {
        return Err(LineError::ShapeMismatch {
            what: "resistivity_ohm_m",
            expected: segments.len(),
            found: resistivity_ohm_m.len(),
        });
    }
    check_positive("frequency_hz", frequency_hz, None)?;
    for (index, &rho) in resistivity_ohm_m.iter().enumerate() {
        check_positive("resistivity_ohm_m", rho, Some(index))?;
    }
    let inductance = partial_inductance_matrix(segments)?;
    let omega = 2.0 * core::f64::consts::PI * frequency_hz;
    let k = segments.len();
    let mut z: Vec<C64> = inductance
        .iter()
        .map(|&l| C64::new(0.0, omega * l))
        .collect();
    for (i, segment) in segments.iter().enumerate() {
        let internal = internal_impedance(segment.radius_m, resistivity_ohm_m[i], omega, i)?;
        z[i * k + i] = z[i * k + i] + internal.scale(segment.axis.length());
    }
    Ok(z)
}
