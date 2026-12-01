//! Symmetrical components and voltage unbalance of a three-phase set (FE
//! bead B-W1-ACNET-06 slice 1). These are pure functions on phasors in
//! fs-acnet's convention (RMS, `exp(+j w t)`). The caller states the phase
//! rotation; there is no default.
//!
//! **Symmetrical components** ([`sequence_components`]) of any three
//! phasors, voltages or currents. With `a = 1∠120°` and `(X_a, X_b, X_c)`
//! stated as an `abc` set (`b` lags `a`):
//!
//! ```text
//! X_0 = (X_a + X_b + X_c) / 3
//! X_1 = (X_a + a X_b + a^2 X_c) / 3
//! X_2 = (X_a + a^2 X_b + a X_c) / 3
//! ```
//!
//! For an `acb` set, `X_1` and `X_2` exchange formulas, so a balanced set
//! of either rotation, stated correctly, is all positive sequence.
//!
//! **Voltage unbalance** ([`voltage_unbalance`]) takes the three line
//! voltages to any common reference and works on their line-to-line set
//! `[V_ab, V_bc, V_ca]` only, so the reference cancels and no
//! line-to-neutral figure is formed. It reports both definitions together:
//! - `max_deviation_ratio`: the largest deviation of a line-to-line
//!   magnitude from their average, over that average (the
//!   maximum-deviation definition);
//! - `negative_sequence_ratio`: `|V_2| / |V_1|` of the line-to-line set.
//!
//! Both are ratios, not percent, and neither is compared with any limit
//! here: a limit is the caller's data. A `negative_sequence_ratio` above 1
//! means the set turns the other way from the stated rotation. Current
//! unbalance has no separate metric; [`sequence_components`] takes
//! currents.

use core::fmt;
use fs_math::c64::C64;

/// `sqrt(3) / 2`, the nearest binary64.
const HALF_SQRT_3: f64 = 0.866_025_403_784_438_6;
/// `a = 1∠120°`.
const A: C64 = C64::new(-0.5, HALF_SQRT_3);
/// `a^2 = 1∠240°`, the conjugate of `a`.
const A2: C64 = C64::new(-0.5, -HALF_SQRT_3);

/// The phase rotation of a three-phase set, as the caller states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rotation {
    /// Phase `b` lags phase `a` by 120°.
    Abc,
    /// Phase `c` lags phase `a` by 120°.
    Acb,
}

/// The symmetrical components of a three-phase set, in the set's unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SequenceComponents {
    /// Zero sequence `X_0`.
    pub zero: C64,
    /// Positive sequence `X_1` (the stated rotation).
    pub positive: C64,
    /// Negative sequence `X_2` (the reverse rotation).
    pub negative: C64,
}

/// The voltage unbalance of a three-phase set, by both definitions, from
/// its line-to-line voltages.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoltageUnbalance {
    /// `[V_ab, V_bc, V_ca]`, in volts: `V_a - V_b`, `V_b - V_c`,
    /// `V_c - V_a`.
    pub line_to_line_v: [C64; 3],
    /// Their magnitudes, in volts.
    pub magnitudes_v: [f64; 3],
    /// The average magnitude, in volts.
    pub average_v: f64,
    /// `max_i ||V_i| - average| / average`.
    pub max_deviation_ratio: f64,
    /// The symmetrical components of the line-to-line set, in volts.
    /// `zero` is zero to rounding: the set closes.
    pub sequences: SequenceComponents,
    /// `|V_2| / |V_1|` of the line-to-line set.
    pub negative_sequence_ratio: f64,
}

/// Typed refusal of the sequence functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceError {
    /// A phasor with a non-finite part, by its position in the set.
    NonFinite {
        /// Position, 0 to 2.
        index: usize,
    },
    /// An intermediate or result overflowed.
    NonFiniteResult,
    /// The three lines are at one potential: every line-to-line magnitude
    /// is zero, so no deviation ratio exists.
    ZeroAverage,
    /// The line-to-line set's positive-sequence component is exactly zero,
    /// so no negative-sequence ratio exists.
    NoPositiveSequence,
}

impl fmt::Display for SequenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { index } => {
                write!(f, "phasor {index} of the three-phase set is not finite")
            }
            Self::NonFiniteResult => f.write_str("a sequence quantity of the set overflowed"),
            Self::ZeroAverage => f.write_str(
                "the three lines are at one potential, so the deviation ratio does not exist",
            ),
            Self::NoPositiveSequence => f.write_str(
                "the line-to-line set's positive-sequence component is zero, so the negative-sequence ratio does not exist",
            ),
        }
    }
}

impl core::error::Error for SequenceError {}

fn finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// `z / 3`, componentwise (one rounding each).
fn third(z: C64) -> C64 {
    C64::new(z.re / 3.0, z.im / 3.0)
}

/// The symmetrical components of `set` (`[X_a, X_b, X_c]`) under the stated
/// rotation (module docs).
///
/// # Errors
/// [`SequenceError::NonFinite`] for a non-finite phasor (the first), and
/// [`SequenceError::NonFiniteResult`] when a component overflows.
pub fn sequence_components(
    set: [C64; 3],
    rotation: Rotation,
) -> Result<SequenceComponents, SequenceError> {
    if let Some(index) = set.iter().position(|&x| !finite(x)) {
        return Err(SequenceError::NonFinite { index });
    }
    let [xa, xb, xc] = set;
    let zero = third(xa + xb + xc);
    let forward = third(xa + A * xb + A2 * xc);
    let reverse = third(xa + A2 * xb + A * xc);
    let (positive, negative) = match rotation {
        Rotation::Abc => (forward, reverse),
        Rotation::Acb => (reverse, forward),
    };
    if [zero, positive, negative].iter().all(|&x| finite(x)) {
        Ok(SequenceComponents {
            zero,
            positive,
            negative,
        })
    } else {
        Err(SequenceError::NonFiniteResult)
    }
}

/// The voltage unbalance of the three line voltages `line_v` (`[V_a, V_b,
/// V_c]`, in volts, to any common reference) under the stated rotation, by
/// both definitions, from their line-to-line set (module docs).
///
/// # Errors
/// [`SequenceError::NonFinite`] for a non-finite line voltage (the first);
/// [`SequenceError::NonFiniteResult`] when a line-to-line voltage, its
/// magnitude, a component or a ratio overflows;
/// [`SequenceError::ZeroAverage`] when the three lines are at one
/// potential; and [`SequenceError::NoPositiveSequence`] when `V_1` of the
/// line-to-line set is exactly zero.
pub fn voltage_unbalance(
    line_v: [C64; 3],
    rotation: Rotation,
) -> Result<VoltageUnbalance, SequenceError> {
    if let Some(index) = line_v.iter().position(|&v| !finite(v)) {
        return Err(SequenceError::NonFinite { index });
    }
    let [va, vb, vc] = line_v;
    let line_to_line_v = [va - vb, vb - vc, vc - va];
    let sequences = match sequence_components(line_to_line_v, rotation) {
        Err(SequenceError::NonFinite { .. }) => return Err(SequenceError::NonFiniteResult),
        other => other?,
    };
    let magnitudes_v = line_to_line_v.map(C64::abs);
    let average_v = (magnitudes_v[0] + magnitudes_v[1] + magnitudes_v[2]) / 3.0;
    if !average_v.is_finite() {
        return Err(SequenceError::NonFiniteResult);
    }
    if average_v == 0.0 {
        return Err(SequenceError::ZeroAverage);
    }
    let deviation = magnitudes_v
        .iter()
        .fold(0.0_f64, |m, v| m.max((v - average_v).abs()));
    let v1 = sequences.positive.abs();
    if v1 == 0.0 {
        return Err(SequenceError::NoPositiveSequence);
    }
    let negative_sequence_ratio = sequences.negative.abs() / v1;
    if !negative_sequence_ratio.is_finite() {
        return Err(SequenceError::NonFiniteResult);
    }
    Ok(VoltageUnbalance {
        line_to_line_v,
        magnitudes_v,
        average_v,
        max_deviation_ratio: deviation / average_v,
        sequences,
        negative_sequence_ratio,
    })
}
