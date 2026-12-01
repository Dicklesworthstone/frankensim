//! The single-phase centre-tapped unit (FE B-W1-ACNET-03, §6.3.1, App.
//! B.2b): one [`CoupledUnit`] whose high winding `H` feeds two low half
//! windings in series, `X1X2` (from `X1` to the centre tap `X2`) and `X2X3`
//! (from `X2` to `X3`). A 120 V line-to-neutral fault and a 240 V
//! line-to-line fault are then both ordinary faults on one model, and the
//! ratio between them follows from the half-winding data, never from a
//! fixed factor. A configuration of the coupled unit, not an element kind
//! of its own (L-10).
//!
//! # Half-winding impedances
//!
//! The three pairs come from one of two forms, both the caller's: FE owns
//! the half-winding policy (which form, which factors, which end of a
//! range).
//!
//! - [`HalfWinding::Declared`]: `Z_H-X1X2`, `Z_H-X2X3` and `Z_X1X2-X2X3`
//!   from data, each on its own test base. The two halves can differ.
//! - [`HalfWinding::Factors`]: each half's `(k_R, k_X)` on the nameplate:
//!   `R_half = k_R R%` and `X_half = k_X X%`, on the nameplate's test base
//!   with the half's voltage. The half-to-half pair follows from the
//!   nameplate. Shorting `X1-X3` with `X2` open makes the halves carry one
//!   current, so `Z_full = (Z_Ha + Z_Hb) / 2 - Z_ab / 4` per unit on the
//!   full rating, and `Z_ab = 2 (Z_Ha + Z_Hb) - 4 Z_full` (for `R` and `X`
//!   separately).
//!
//! With neither (`halves: None`), [`CentreTappedUnit::element`] refuses
//! with `MissingInput { input: "half_winding_impedance" }`. Nothing here
//! picks a factor, a range end or a default.
//!
//! The half-to-half pair can come out negative, for example with both
//! halves at `k_X` 0.90. The linear entry points admit such a unit;
//! the nonlinear steady state and continuation refuse it
//! (`NonPassiveLeakage`), as for any coupled unit.

use crate::coupled::{bad, positive};
use crate::{
    AcNetError, CoupledUnit, Element, ElementKind, LeakagePair, Magnetizing, TestBase, Winding,
};

/// The high winding's id in the unit.
const H: &str = "H";
/// The first half's id (`X1` to `X2`).
const X1X2: &str = "X1X2";
/// The second half's id (`X2` to `X3`).
const X2X3: &str = "X2X3";

/// One pair's declared impedance on its test base.
#[derive(Debug, Clone, PartialEq)]
pub struct HalfPair {
    /// Resistance, in percent on the test base.
    pub r_pct: f64,
    /// Reactance, in percent on the test base.
    pub x_pct: f64,
    /// Where it was measured: the test power, the two windings' taps (in
    /// the pair's order: `H` then the half, or `X1X2` then `X2X3`) and the
    /// resistance's reference temperature.
    pub base: TestBase,
}

/// One half's multipliers on the nameplate `%R` and `%X`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfFactors {
    /// `k_R`: the half's `%R` over the nameplate `%R`.
    pub k_r: f64,
    /// `k_X`: the half's `%X` over the nameplate `%X`.
    pub k_x: f64,
}

/// Where the three pairs come from.
#[derive(Debug, Clone, PartialEq)]
pub enum HalfWinding {
    /// All three pairs from data.
    Declared {
        /// `Z_H-X1X2`.
        h_x1x2: HalfPair,
        /// `Z_H-X2X3`.
        h_x2x3: HalfPair,
        /// `Z_X1X2-X2X3`.
        x1x2_x2x3: HalfPair,
    },
    /// Each half's factors on the nameplate; the half-to-half pair from the
    /// nameplate relation.
    Factors {
        /// The `X1X2` half's factors.
        x1x2: HalfFactors,
        /// The `X2X3` half's factors.
        x2x3: HalfFactors,
    },
}

/// A single-phase centre-tapped unit.
#[derive(Debug, Clone, PartialEq)]
pub struct CentreTappedUnit {
    /// Rated apparent power, in volt-amperes (the full winding's).
    pub s_rated_va: f64,
    /// The high winding's terminals, `[pos, neg]`.
    pub high: [String; 2],
    /// The high winding's rated voltage, in volts.
    pub v_high_v: f64,
    /// The high winding's operating tap (1 is rated).
    pub high_tap: f64,
    /// The low terminals `[X1, X2, X3]`; `X2` is the centre tap.
    pub low: [String; 3],
    /// Each half's rated voltage, in volts (the full low winding is twice
    /// it).
    pub v_half_v: f64,
    /// Both halves' operating tap (1 is rated).
    pub low_tap: f64,
    /// Nameplate resistance, `H` to `X1-X3` with `X2` open, in percent on
    /// `base`.
    pub r_pct: f64,
    /// Nameplate reactance, in percent on `base`.
    pub x_pct: f64,
    /// The nameplate's test base: its power, the high and low taps (in that
    /// order) and the resistance's reference temperature.
    pub base: TestBase,
    /// The half-winding data; `None` is refused (`MissingInput`).
    pub halves: Option<HalfWinding>,
    /// Optional magnetizing branch, across winding `H`, `X1X2` or `X2X3`.
    pub magnetizing: Option<Magnetizing>,
}

impl CentreTappedUnit {
    /// The unit as one coupled-unit element `id`, with windings `H`
    /// (`high[0]` to `high[1]`), `X1X2` (`X1` to `X2`) and `X2X3` (`X2` to
    /// `X3`).
    ///
    /// # Errors
    /// - [`AcNetError::EmptyName`] for an empty `id`;
    /// - [`AcNetError::NonFinite`] or [`AcNetError::BadCoupledUnit`] for a
    ///   rating, voltage, tap or factor that is not finite and positive, a
    ///   nameplate `%R` or `%X` that is not finite, or low terminals that
    ///   name one node twice;
    /// - [`AcNetError::MissingInput`] (`half_winding_impedance`) when
    ///   `halves` is `None`.
    ///
    /// The unit's own description (pair values, taps against test taps,
    /// magnetizing) is checked where it is stamped.
    pub fn element(&self, id: &str) -> Result<Element, AcNetError> {
        if id.is_empty() {
            return Err(AcNetError::EmptyName {
                what: "centre-tapped unit",
                index: 0,
            });
        }
        positive(self.s_rated_va, id, "s_rated_va")?;
        positive(self.v_high_v, id, "v_high_v")?;
        positive(self.high_tap, id, "high_tap")?;
        positive(self.v_half_v, id, "v_half_v")?;
        positive(self.low_tap, id, "low_tap")?;
        for (value, field) in [(self.r_pct, "r_pct"), (self.x_pct, "x_pct")] {
            if !value.is_finite() {
                return Err(AcNetError::NonFinite {
                    element: id.to_string(),
                    field,
                });
            }
        }
        let [x1, x2, x3] = &self.low;
        if x1 == x2 || x2 == x3 || x1 == x3 {
            return Err(bad(
                id,
                "a centre-tapped unit's low terminals name one node twice",
                &[X1X2, X2X3],
            ));
        }
        let Some(halves) = &self.halves else {
            return Err(AcNetError::MissingInput {
                element: id.to_string(),
                input: "half_winding_impedance",
            });
        };
        let leakage = self.leakage(id, halves)?;
        let winding = |w: &str, pos: &String, neg: &String, v: f64, tap: f64| Winding {
            id: w.to_string(),
            pos: pos.clone(),
            neg: neg.clone(),
            v_rated_v: v,
            tap,
        };
        let unit = CoupledUnit {
            s_rated_va: self.s_rated_va,
            windings: vec![
                winding(
                    H,
                    &self.high[0],
                    &self.high[1],
                    self.v_high_v,
                    self.high_tap,
                ),
                winding(X1X2, x1, x2, self.v_half_v, self.low_tap),
                winding(X2X3, x2, x3, self.v_half_v, self.low_tap),
            ],
            leakage,
            magnetizing: self.magnetizing.clone(),
        };
        Ok(Element {
            id: id.to_string(),
            kind: ElementKind::CoupledUnit(unit),
        })
    }

    /// The three pairs `H-X1X2`, `H-X2X3` and `X1X2-X2X3` from `halves`.
    fn leakage(&self, id: &str, halves: &HalfWinding) -> Result<Vec<LeakagePair>, AcNetError> {
        let pair = |a: &str, b: &str, p: &HalfPair| LeakagePair {
            windings: [a.to_string(), b.to_string()],
            r_pct: p.r_pct,
            x_pct: p.x_pct,
            base: p.base.clone(),
        };
        Ok(match halves {
            HalfWinding::Declared {
                h_x1x2,
                h_x2x3,
                x1x2_x2x3,
            } => vec![
                pair(H, X1X2, h_x1x2),
                pair(H, X2X3, h_x2x3),
                pair(X1X2, X2X3, x1x2_x2x3),
            ],
            HalfWinding::Factors { x1x2, x2x3 } => {
                for (f, k_r, k_x) in [
                    (x1x2, "halves.x1x2.k_r", "halves.x1x2.k_x"),
                    (x2x3, "halves.x2x3.k_r", "halves.x2x3.k_x"),
                ] {
                    positive(f.k_r, id, k_r)?;
                    positive(f.k_x, id, k_x)?;
                }
                let (r, x) = (self.r_pct, self.x_pct);
                let half = |f: &HalfFactors| HalfPair {
                    r_pct: f.k_r * r,
                    x_pct: f.k_x * x,
                    base: self.base.clone(),
                };
                let (a, b) = (half(x1x2), half(x2x3));
                let ab = HalfPair {
                    r_pct: 2.0 * (a.r_pct + b.r_pct) - 4.0 * r,
                    x_pct: 2.0 * (a.x_pct + b.x_pct) - 4.0 * x,
                    base: TestBase {
                        taps: [self.base.taps[1], self.base.taps[1]],
                        ..self.base.clone()
                    },
                };
                vec![pair(H, X1X2, &a), pair(H, X2X3, &b), pair(X1X2, X2X3, &ab)]
            }
        })
    }
}
