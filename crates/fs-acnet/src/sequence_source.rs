//! A three-phase four-wire source stated by its sequence impedances (FE
//! plan §5.5; bead B-W1-STUDY-03).
//!
//! A utility service is stated as a voltage, a positive-sequence impedance
//! `Z1` and a zero-sequence impedance `Z0`. With `I` the current out of each
//! line into the network and `Z2 = Z1`, its terminals obey
//!
//! ```text
//! V_k - V_neutral = E_k - Z1 I_k - (Z0 - Z1)/3 (I_a + I_b + I_c)
//! ```
//!
//! which is three EMFs behind `Z1` that meet at an internal star point, and
//! `(Z0 - Z1)/3` from there to the neutral. The expansion is exact for every
//! `Z0`, `Z0 = 0` included, and it is linear in both impedances, so the
//! separate-R and separate-X networks of [`crate::x_over_r`] and an
//! impedance taken at a harmonic order are those of the stated source.
//!
//! Where `Z0` is below `Z1` the neutral branch has a negative resistance or
//! reactance. Only the source as a whole is passive then, and
//! [`crate::peak_multimode`], which reads its branches one at a time,
//! refuses it and names that branch.
//!
//! # Not covered
//!
//! `Z2` is stated and must equal `Z1`. A rotating machine and an inverter
//! have another negative-sequence impedance, which needs a source that is
//! not reciprocal; this one refuses it instead of taking `Z1` for it.

use fs_math::c64::C64;

use crate::{AcNetError, Element, ElementKind};

/// A difference `|Z0 - Z1|` below this share of `|Z1|` is rounding: the star
/// point is then the neutral itself.
const EQUAL_REL_TOL: f64 = 1e-12;

/// A grounded or ungrounded wye source with `Z2 = Z1` and its own `Z0`.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceSource {
    /// Line nodes a, b and c.
    pub lines: [String; 3],
    /// The neutral node.
    pub neutral: String,
    /// Open-circuit line-to-neutral EMF of each line, in volts.
    pub emf_v: [C64; 3],
    /// Positive-sequence impedance, in ohms.
    pub z1_ohm: C64,
    /// Negative-sequence impedance, in ohms; must equal `z1_ohm`.
    pub z2_ohm: C64,
    /// Zero-sequence impedance, in ohms, with any impedance between the
    /// source's star point and `neutral` in it (three times over).
    pub z0_ohm: C64,
}

/// A sequence source as network elements.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceSourceElements {
    /// The Thevenin sources `{id}.a`, `{id}.b` and `{id}.c`, one per line,
    /// then the neutral branch `{id}.n` unless `Z0 = Z1`.
    pub elements: Vec<Element>,
    /// The internal star point `{id}.s`, a node the network must declare;
    /// `None` when `Z0 = Z1`, where the lines return to the neutral itself.
    pub star: Option<String>,
    /// The neutral branch's impedance `(Z0 - Z1)/3`, in ohms; zero without
    /// the branch.
    pub neutral_ohm: C64,
}

impl SequenceSource {
    /// The source as three Thevenin sources and a neutral branch.
    ///
    /// # Errors
    /// [`AcNetError::BadSequenceSource`] for a value that is not finite, a
    /// zero `Z1`, a negative resistance, a `Z2` other than `Z1`, or lines
    /// and a neutral that are not four different nodes.
    pub fn elements(&self, id: &str) -> Result<SequenceSourceElements, AcNetError> {
        let refuse = |reason| {
            Err(AcNetError::BadSequenceSource {
                element: id.to_string(),
                reason,
            })
        };
        let impedances = [self.z1_ohm, self.z2_ohm, self.z0_ohm];
        if impedances
            .iter()
            .chain(&self.emf_v)
            .any(|v| !(v.re.is_finite() && v.im.is_finite()))
        {
            return refuse("every EMF and impedance must be finite");
        }
        if self.z1_ohm == C64::ZERO {
            return refuse("z1_ohm must not be zero; an ideal source has its own element");
        }
        if impedances.iter().any(|z| z.re < 0.0) {
            return refuse("a sequence resistance must not be negative");
        }
        if self.z2_ohm != self.z1_ohm {
            return refuse(
                "z2_ohm must equal z1_ohm; a machine or an inverter with another negative-sequence impedance is not modelled",
            );
        }
        let [a, b, c] = &self.lines;
        let n = &self.neutral;
        if a == b || b == c || a == c || self.lines.contains(n) {
            return refuse("the three lines and the neutral must be four different nodes");
        }
        let difference = self.z0_ohm - self.z1_ohm;
        let equal = difference.abs() <= EQUAL_REL_TOL * self.z1_ohm.abs();
        let star = (!equal).then(|| format!("{id}.s"));
        let returns_at = star.as_ref().unwrap_or(n);
        let mut elements: Vec<Element> = ["a", "b", "c"]
            .iter()
            .zip(&self.lines)
            .zip(&self.emf_v)
            .map(|((phase, line), &emf)| Element {
                id: format!("{id}.{phase}"),
                kind: ElementKind::TheveninSource {
                    pos: line.clone(),
                    neg: returns_at.clone(),
                    emf,
                    z: self.z1_ohm,
                },
            })
            .collect();
        let mut neutral_ohm = C64::ZERO;
        if let Some(star) = &star {
            neutral_ohm = difference.scale(1.0 / 3.0);
            elements.push(Element {
                id: format!("{id}.n"),
                kind: ElementKind::Impedance {
                    a: star.clone(),
                    b: n.clone(),
                    z: neutral_ohm,
                },
            });
        }
        Ok(SequenceSourceElements {
            elements,
            star,
            neutral_ohm,
        })
    }
}
