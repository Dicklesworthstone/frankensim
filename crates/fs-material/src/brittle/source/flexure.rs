//! Ordered four-point bending failures. A rank identifies an observation,
//! never a continuous probability coordinate or a crack-band coefficient.

use crate::MaterialError;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, PropertyUsageReceipt, PropertyValue, QueryPoint,
    SelectionPolicy, UncertaintyModel,
};
use fs_qty::{Dims, Length, Pressure, QuantitySpec, Velocity};

/// Applied flexural stress at failure, including the effects of specimen preparation.
pub const FAILURE_STRESS: &str = "four_point_flexural_failure_stress";

/// A complete observed population at one geometry, finish and loading protocol.
/// The sample and its reading ranges carry no probability or confidence guarantee.
#[derive(Debug, PartialEq)]
pub struct FlexuralFailureSample<'a> {
    ordered_pa: &'a [(f64, f64)],
    read_fraction: f64,
    receipt: PropertyUsageReceipt,
}

fn invalid(what: impl Into<String>) -> MaterialError {
    MaterialError::Parameters { what: what.into() }
}

impl<'a> FlexuralFailureSample<'a> {
    /// Select the full rank series. Supply only the fixed specimen and test
    /// coordinates. Treatment codes 0, 1 and 2 denote annealed, heat strengthened
    /// and fully tempered. Unknown duration, flaw history and individual residual
    /// stress must be requested explicitly as unknown, even at a known speed.
    ///
    /// # Errors
    /// Refuses missing, ambiguous, censored, pooled or interpolated observations,
    /// untyped or unsupported conditions and nonphysical reading intervals.
    pub fn resolve(claims: &'a ClaimSet, at: &QueryPoint) -> Result<Self, MaterialError> {
        let fixed = [
            ("beam_length", Length::DIMS),
            ("beam_width", Length::DIMS),
            ("beam_thickness", Length::DIMS),
            ("crosshead_speed", Velocity::DIMS),
            ("thermal_treatment", Dims::NONE),
            ("beam_standing", Dims::NONE),
            ("ground_polished", Dims::NONE),
            ("damage_history_known", Dims::NONE),
            ("load_duration_known", Dims::NONE),
            ("specimen_prestress_known", Dims::NONE),
            ("censored_count", Dims::NONE),
        ];
        if at.axes().len() != fixed.len() {
            return Err(invalid(
                "expected only the fixed four-point bending conditions",
            ));
        }
        for (axis, dims) in fixed {
            let Some(&x) = at.axes().get(axis) else {
                return Err(invalid(format!("missing bending coordinate {axis}")));
            };
            let supported = match axis {
                "thermal_treatment" => matches!(x, 0.0 | 1.0 | 2.0),
                "beam_standing" => matches!(x, 0.0 | 1.0),
                "ground_polished" => x == 1.0,
                _ if dims == Dims::NONE => x == 0.0,
                _ => x > 0.0,
            };
            if !supported
                || at.axis_quantities().get(axis) != Some(&QuantitySpec::dimensional(dims))
            {
                return Err(invalid(format!("unsupported bending coordinate {axis}")));
            }
        }
        let rank = "failure_rank";
        let query = |r| {
            let p = at
                .clone()
                .with_quantity(rank, QuantitySpec::dimensional(Dims::NONE), r)
                .map_err(|e| invalid(e.to_string()))?;
            claims
                .query(FAILURE_STRESS, &p, SelectionPolicy::SingleClaimOnly)
                .map(|answer| answer.receipt)
                .map_err(|e| invalid(e.to_string()))
        };
        let receipt = query(1.0)?;
        let claim = claims
            .claim(receipt.selected)
            .ok_or_else(|| invalid("missing bending claim"))?;
        let PropertyValue::Curve {
            abscissa,
            abscissa_dims,
            knots,
            ..
        } = &claim.value
        else {
            return Err(invalid("expected ordered bending failures"));
        };
        let UncertaintyModel::Range {
            half_width,
            relative: true,
        } = claim.uncertainty
        else {
            return Err(invalid("expected a relative graph reading range"));
        };
        if !receipt.observation_backed
            || *abscissa != rank
            || *abscissa_dims != Dims::NONE
            || claim.key.quantity() != QuantitySpec::dimensional(Pressure::DIMS)
            || claim.interpolation != InterpolationPolicy::TabulatedOnly
            || !(0.0..1.0).contains(&half_width)
            || claim.validity.bound(rank) != Some((1.0, knots.len() as f64))
            || claim.validity.axis_quantities() != &receipt.axis_quantities
            || at
                .axes()
                .iter()
                .any(|(key, &x)| claim.validity.bound(key) != Some((x, x)))
        {
            return Err(invalid(
                "expected a single observed four-point bending protocol",
            ));
        }
        let mut previous = 0.0;
        for (i, &(r, stress)) in knots.iter().enumerate() {
            if r != (i + 1) as f64
                || stress < previous
                || stress * (1.0 - half_width) <= 0.0
                || !(stress * (1.0 + half_width)).is_finite()
                || (i > 0 && query(r)?.selected != receipt.selected)
            {
                return Err(invalid(format!("invalid bending failure at rank {r}")));
            }
            previous = stress;
        }
        Ok(Self {
            ordered_pa: knots,
            read_fraction: half_width,
            receipt,
        })
    }

    /// Selection at rank one. Every rank was checked against this same source.
    #[must_use]
    pub fn receipt(&self) -> &PropertyUsageReceipt {
        &self.receipt
    }

    /// One-based ranks and observed failure stresses in Pa, ties retained.
    #[must_use]
    pub fn observations(&self) -> &[(f64, f64)] {
        self.ordered_pa
    }

    /// Minimum and maximum counts failed at or below an applied bending
    /// stress. Only graph reading uncertainty enters these inclusive bounds.
    ///
    /// # Errors
    /// Refuses negative or nonfinite stress.
    pub fn failed_by(&self, stress_pa: f64) -> Result<(usize, usize), MaterialError> {
        if !stress_pa.is_finite() || stress_pa < 0.0 {
            return Err(invalid("expected finite nonnegative flexural stress in Pa"));
        }
        let count = |factor| {
            self.ordered_pa
                .partition_point(|&(_, s)| s * factor <= stress_pa)
        };
        Ok((
            count(1.0 + self.read_fraction),
            count(1.0 - self.read_fraction),
        ))
    }
}
