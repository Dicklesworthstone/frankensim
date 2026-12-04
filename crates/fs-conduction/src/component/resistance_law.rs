//! A contact resistance that follows the temperatures of its two traces.
//!
//! A [`TraceContact`](super::TraceContact) states the owner's contact between
//! two trace ports at one resistance. [`TraceResistanceLaw`] is that
//! resistance as the card gives it at the temperatures of the two traces: at
//! every quadrature point the contact's conductance is its conductance at the
//! law's reference resistance times [`TraceResistanceLaw::factor`], which is
//! `R''_ref / R''(T_a, T_b)`. fs-system's `ConductanceMatrix::following`
//! takes that factor through its `ConductanceLaw` hook, and the element then
//! is the owner's pointwise temperature contact
//! (`interface::temperature::TemperatureContact::new_pointwise` and
//! `new_nonmatching`) between two bodies on the kernel.
//!
//! The card is asked as the owner asks it. A claim is selected once, at the
//! reference point, and pinned: a later state cannot switch claims where the
//! claim's support ends. Every other coordinate of the reference point
//! (pressure, finish, medium) stays where it was declared. A state the pinned
//! claim has no answer for is refused with fs-matdb's reason; nothing is
//! clamped or extrapolated.
//!
//! The slope is the one the owner's Newton tangent takes
//! (`TemperatureContacts::linearize_temperature_for_newton`): of a linear
//! curve, the right segment's at an interior knot and the inward segment's
//! at either end, from the same function.
//!
//! No claim: a claim that is a surface over a temperature coordinate, and
//! any interpolation other than a constant scalar or a linear curve, is
//! refused when the law is bound. No material state (a liquid fraction)
//! enters the query.

use fs_matdb::{
    InterfaceSystemCard, InterpolationPolicy, PropertyValue, QueryPoint, SelectionPolicy,
};

use crate::ConductionError;
use crate::interface::InterfaceResistance;
use crate::interface::temperature::TemperatureContactCoordinates;
use crate::interface::temperature::tangent::newton_segment_slope;

/// Which trace temperature coordinate drives a [`Slope::Curve`] claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CurveCoordinate {
    Mean,
    SideA,
    SideB,
}

/// The pinned claim's validity bounds on the law's declared temperature axes.
///
/// All non-temperature axes, axis descriptors, property dims, and claim-pin
/// checks stay invariant after [`TraceResistanceLaw::bind`], so checking the
/// changing temperature coordinate(s) against these bounds decides in-domain
/// membership without rebuilding a `QueryPoint` or `PropertyUsageReceipt`.
#[derive(Debug, Clone, PartialEq)]
enum TemperatureBounds {
    Mean(Option<(f64, f64)>),
    TwoSided([Option<(f64, f64)>; 2]),
}

/// How the pinned claim's resistance moves with the two trace temperatures.
#[derive(Debug, Clone, PartialEq)]
enum Slope {
    /// It does not: a scalar, or a claim over coordinates that are not the
    /// law's temperatures.
    Level,
    /// A linear curve over the temperature coordinate `axis`, and the share
    /// of either trace's temperature in that coordinate.
    Curve {
        axis: String,
        coordinate: CurveCoordinate,
        knots: Vec<(f64, f64)>,
        shares: [f64; 2],
    },
}

/// An interface card's area-specific contact resistance at the temperatures
/// of two traces, relative to its value at a reference point.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceResistanceLaw {
    name: String,
    card: InterfaceSystemCard,
    reference_point: QueryPoint,
    coordinates: TemperatureContactCoordinates,
    reference: InterfaceResistance,
    bounds: TemperatureBounds,
    slope: Slope,
}

impl TraceResistanceLaw {
    /// Selects one claim of `card` at `point` under `selection` and pins it.
    ///
    /// `coordinates` names the card's temperature coordinates: one axis that
    /// follows the mean of the two trace temperatures, or two that follow
    /// side A's and side B's. `point` holds a reference value of each and
    /// every other coordinate the card asks for. The contact itself is built
    /// at [`Self::reference_resistance`].
    ///
    /// # Errors
    /// The owner's refusals of a temperature contact's reference: a blank or
    /// repeated temperature axis, a reference point without a positive
    /// absolute temperature on each, and fs-matdb's refusal of the query. A
    /// claim this law does not carry (module documentation) is refused too.
    pub fn bind(
        name: impl Into<String>,
        card: &InterfaceSystemCard,
        point: &QueryPoint,
        coordinates: TemperatureContactCoordinates,
        selection: SelectionPolicy,
    ) -> Result<Self, ConductionError> {
        let name = name.into();
        coordinates.admit_reference(&name, point)?;
        let reference = InterfaceResistance::from_card(&name, card, point, selection)?;
        let claim = card
            .claims()
            .claim(reference.receipt().selected)
            .ok_or_else(|| refused(&name, "the selected contact claim is missing"))?;
        let bounds = match &coordinates {
            TemperatureContactCoordinates::Mean(axis) => {
                TemperatureBounds::Mean(claim.validity.bound(axis))
            }
            TemperatureContactCoordinates::TwoSided([axis_a, axis_b]) => {
                TemperatureBounds::TwoSided([
                    claim.validity.bound(axis_a),
                    claim.validity.bound(axis_b),
                ])
            }
        };
        let curve_coordinate = |axis: &str| -> Option<(CurveCoordinate, [f64; 2])> {
            match &coordinates {
                TemperatureContactCoordinates::Mean(temperature) if axis == temperature => {
                    Some((CurveCoordinate::Mean, [0.5; 2]))
                }
                TemperatureContactCoordinates::TwoSided([axis_a, axis_b]) => {
                    if axis == axis_a {
                        Some((CurveCoordinate::SideA, [1.0, 0.0]))
                    } else if axis == axis_b {
                        Some((CurveCoordinate::SideB, [0.0, 1.0]))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        // Whether a claim's axis is one of the law's temperature coordinates.
        let follows = |axis: &String| coordinates.axes().contains(axis);
        let slope = match (&claim.value, &claim.interpolation) {
            (PropertyValue::Scalar { .. }, InterpolationPolicy::ConstantWithinValidity) => {
                Slope::Level
            }
            (
                PropertyValue::Curve {
                    abscissa, knots, ..
                },
                InterpolationPolicy::LinearInside,
            ) => {
                if let Some((coordinate, shares)) = curve_coordinate(abscissa) {
                    Slope::Curve {
                        axis: abscissa.clone(),
                        coordinate,
                        knots: knots.clone(),
                        shares,
                    }
                } else {
                    Slope::Level
                }
            }
            (PropertyValue::Surface2D { axes, .. }, InterpolationPolicy::LinearInside)
                if !axes.iter().any(follows) =>
            {
                Slope::Level
            }
            _ => {
                return Err(refused(
                    &name,
                    "a trace resistance law carries a constant scalar or a linear curve; a surface over a temperature coordinate, and any other interpolation, is not built",
                ));
            }
        };
        Ok(Self {
            name,
            card: card.clone(),
            reference_point: point.clone(),
            coordinates,
            reference,
            bounds,
            slope,
        })
    }

    /// The interface's name, as the card's refusals print it.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The card's answer at the reference point, with its receipt: the
    /// resistance the contact is built at, where [`Self::factor`] is one.
    #[must_use]
    pub const fn reference_resistance(&self) -> &InterfaceResistance {
        &self.reference
    }

    /// The card's temperature coordinates.
    #[must_use]
    pub const fn coordinates(&self) -> &TemperatureContactCoordinates {
        &self.coordinates
    }

    /// `R''_ref / R''(T_a, T_b)`, the factor on a contact point's conductance
    /// at the temperatures `kelvin_a` and `kelvin_b` of the two traces there,
    /// and its partial derivatives with respect to them [1/K].
    ///
    /// # Errors
    /// [`ConductionError::Interface`] for a temperature that is not positive
    /// and finite, and for a state the pinned claim has no answer for, with
    /// the reason fs-matdb gave.
    pub fn factor(&self, kelvin_a: f64, kelvin_b: f64) -> Result<(f64, [f64; 2]), ConductionError> {
        if let Some(fast) = self.factor_in_domain(kelvin_a, kelvin_b)? {
            return Ok(fast);
        }
        self.factor_slow(kelvin_a, kelvin_b)
    }

    /// Zero-allocation fast path for positive, in-domain temperatures.
    ///
    /// [`Self::bind`] already admitted the card, property, pinned claim,
    /// non-temperature coordinates, axis descriptors, and portable receipt
    /// shape. Only the declared temperature coordinate(s) move here; any
    /// invalid, out-of-validity, or out-of-knot-span state returns `Ok(None)`
    /// so [`Self::factor_slow`] returns fs-matdb's exact refusal verbatim.
    fn factor_in_domain(
        &self,
        kelvin_a: f64,
        kelvin_b: f64,
    ) -> Result<Option<(f64, [f64; 2])>, ConductionError> {
        if !(kelvin_a.is_finite() && kelvin_a > 0.0 && kelvin_b.is_finite() && kelvin_b > 0.0) {
            return Ok(None);
        }
        let in_bound = |value: f64, bound: Option<(f64, f64)>| -> bool {
            bound.is_none_or(|(lo, hi)| value >= lo && value <= hi)
        };
        let mean_k = match self.bounds {
            TemperatureBounds::Mean(bound) => {
                // Bit-identical to `TemperatureContactCoordinates::query_point_at`.
                let mean = 0.5 * kelvin_a + 0.5 * kelvin_b;
                if !(mean.is_finite() && mean > 0.0 && in_bound(mean, bound)) {
                    return Ok(None);
                }
                mean
            }
            TemperatureBounds::TwoSided([bound_a, bound_b]) => {
                if !(in_bound(kelvin_a, bound_a) && in_bound(kelvin_b, bound_b)) {
                    return Ok(None);
                }
                0.0
            }
        };
        match &self.slope {
            Slope::Level => Ok(Some((1.0, [0.0; 2]))),
            Slope::Curve {
                coordinate,
                knots,
                shares,
                ..
            } => {
                let value = match coordinate {
                    CurveCoordinate::Mean => mean_k,
                    CurveCoordinate::SideA => kelvin_a,
                    CurveCoordinate::SideB => kelvin_b,
                };
                if knots.len() < 2 || value < knots[0].0 || value > knots[knots.len() - 1].0 {
                    return Ok(None);
                }
                // Bit-identical to `fs_matdb::query::evaluate` (`LinearInside`).
                let idx = knots.partition_point(|&(kx, _)| kx < value);
                let resistance = if knots[idx].0.to_bits() == value.to_bits() {
                    knots[idx].1
                } else {
                    let (x0, y0) = knots[idx - 1];
                    let (x1, y1) = knots[idx];
                    let t = (value - x0) / (x1 - x0);
                    y0 + t * (y1 - y0)
                };
                if !(resistance.is_finite() && resistance > 0.0) {
                    return Ok(None);
                }
                let factor = self.reference.value_m2_k_per_w() / resistance;
                let slope = newton_segment_slope(&self.name, knots, value)?;
                // d(R_ref / R) = -(R_ref / R) dR / R.
                let partials = shares.map(|share| -(share * slope / resistance) * factor);
                Ok(Some((factor, partials)))
            }
        }
    }

    fn factor_slow(
        &self,
        kelvin_a: f64,
        kelvin_b: f64,
    ) -> Result<(f64, [f64; 2]), ConductionError> {
        let point = self.coordinates.query_point_at(
            &self.name,
            &self.reference_point,
            [kelvin_a, kelvin_b],
        )?;
        let here = InterfaceResistance::from_card_pinned(
            &self.name,
            &self.card,
            &point,
            self.reference.receipt().selected,
        )?;
        let resistance = here.value_m2_k_per_w();
        let factor = self.reference.value_m2_k_per_w() / resistance;
        let partials = match &self.slope {
            Slope::Level => [0.0; 2],
            Slope::Curve {
                axis,
                knots,
                shares,
                ..
            } => {
                let value = *point.axes().get(axis).ok_or_else(|| {
                    refused(
                        &self.name,
                        "the law's curve lost its temperature coordinate",
                    )
                })?;
                let slope = newton_segment_slope(&self.name, knots, value)?;
                // d(R_ref / R) = -(R_ref / R) dR / R.
                shares.map(|share| -(share * slope / resistance) * factor)
            }
        };
        Ok((factor, partials))
    }

    /// Words that identify the law: a hash of the card, the pinned claim, the
    /// temperature coordinates and the reference point, as four words.
    pub fn identity_words(&self, words: &mut Vec<u64>) {
        fn text(hasher: &mut fs_blake3::DomainHasher, text: &str) {
            hasher.update(&(text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        let mut hasher = fs_blake3::DomainHasher::new("fs-conduction/trace-resistance-law/v1");
        hasher.update(self.card.content_hash().as_bytes());
        hasher.update(self.reference.receipt().selected.0.as_bytes());
        let axes = self.coordinates.axes();
        hasher.update(&(axes.len() as u64).to_le_bytes());
        for axis in axes {
            text(&mut hasher, axis);
        }
        for (axis, value) in self.reference_point.axes() {
            text(&mut hasher, axis);
            hasher.update(&value.to_bits().to_le_bytes());
        }
        let hash = hasher.finalize();
        for word in hash.as_bytes().as_chunks::<8>().0 {
            words.push(u64::from_le_bytes(*word));
        }
    }
}

fn refused(name: &str, what: &str) -> ConductionError {
    ConductionError::Interface {
        interface: name.into(),
        what: what.into(),
        fix: "bind the law to a claim that is a constant scalar or a linear curve over the declared temperature coordinate, and keep both traces inside it".into(),
    }
}

#[cfg(test)]
mod tests {
    use fs_evidence::ValidityDomain;
    use fs_matdb::{
        ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, PropertyClaim,
        PropertyKey, PropertyValue, Provenance, QueryPoint, SelectionPolicy, SurfaceSpec,
        SystemContext, UncertaintyModel,
    };

    use super::*;
    use crate::{
        AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
        TEMPERATURE_DIMS,
    };

    fn make_card(
        value: PropertyValue,
        interpolation: InterpolationPolicy,
        validity: ValidityDomain,
    ) -> InterfaceSystemCard {
        let surface = |name: &str| SurfaceSpec {
            material: MaterialStateId {
                chemistry: name.into(),
                phase: "solid".into(),
                process: "as-fixtured".into(),
                revision: 0,
            },
            texture_frame: "normal".into(),
        };
        let mut claims = ClaimSet::new();
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(
                    AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                    AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
                ),
                value,
                validity,
                uncertainty: UncertaintyModel::Unstated,
                interpolation,
                observations: Vec::new(),
                provenance: Provenance {
                    source: "unit test".into(),
                    license: "internal-test-use".into(),
                    artifact: None,
                },
            })
            .unwrap();
        InterfaceSystemCard::assemble(
            surface("a"),
            surface("b"),
            SystemContext {
                medium: "dry".into(),
                third_body: None,
                environment: "vacuum".into(),
                history: "unaged".into(),
            },
            claims,
            Vec::new(),
        )
        .unwrap()
    }

    fn assert_fast_matches_slow(law: &TraceResistanceLaw, samples: &[(f64, f64)]) {
        for &(a, b) in samples {
            let fast = law.factor(a, b);
            let slow = law.factor_slow(a, b);
            match (fast, slow) {
                (Ok((ff, fp)), Ok((sf, sp))) => {
                    assert_eq!(
                        ff.to_bits(),
                        sf.to_bits(),
                        "factor bits differ at ({a}, {b})"
                    );
                    assert_eq!(
                        fp.map(f64::to_bits),
                        sp.map(f64::to_bits),
                        "partials bits differ at ({a}, {b})"
                    );
                }
                (Err(fe), Err(se)) => {
                    assert_eq!(
                        fe.to_string(),
                        se.to_string(),
                        "refusal differs at ({a}, {b})"
                    );
                }
                (fast, slow) => {
                    panic!("fast/slow outcome mismatch at ({a}, {b}): {fast:?} vs {slow:?}")
                }
            }
        }
    }

    #[test]
    fn fast_path_is_bit_and_refusal_identical_to_slow_path() {
        let knots = vec![(280.0, 1.4e-3), (345.0, 8.0e-4), (430.0, 5.0e-4)];
        // Wider validity than knot span exercises the OutsideKnotSpan fallback too.
        let curve_card = make_card(
            PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: TEMPERATURE_DIMS,
                knots: knots.clone(),
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            InterpolationPolicy::LinearInside,
            ValidityDomain::unconstrained().with("T", 260.0, 450.0),
        );
        let mean_law = TraceResistanceLaw::bind(
            "mean-curve",
            &curve_card,
            &QueryPoint::new().with("T", 320.0).unwrap(),
            TemperatureContactCoordinates::Mean("T".into()),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
        assert_fast_matches_slow(
            &mean_law,
            &[
                (280.0, 280.0),
                (345.0, 345.0),
                (430.0, 430.0),
                (310.5, 329.5),
                (391.25, 412.75),
                (270.0, 270.0), // inside validity, outside knot span
                (440.0, 440.0), // inside validity, outside knot span
                (250.0, 250.0), // outside validity
                (460.0, 460.0), // outside validity
                (0.0, 300.0),
                (-1.0, 300.0),
                (f64::NAN, 300.0),
                (f64::INFINITY, 300.0),
            ],
        );

        // Two-sided curve over side B, plus validity on both sides.
        let kelvin = fs_qty::QuantitySpec::semantic(fs_qty::semantic::SemanticType::new(
            fs_qty::semantic::QuantityKind::AbsoluteTemperature,
            fs_qty::semantic::ValueForm::Static,
        ));
        let side_b_card = make_card(
            PropertyValue::Curve {
                abscissa: "TB".into(),
                abscissa_dims: TEMPERATURE_DIMS,
                knots,
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            InterpolationPolicy::LinearInside,
            ValidityDomain::unconstrained()
                .with_quantity("TA", kelvin, 250.0, 450.0)
                .with_quantity("TB", kelvin, 280.0, 430.0),
        );
        let side_b_law = TraceResistanceLaw::bind(
            "side-b-curve",
            &side_b_card,
            &QueryPoint::new()
                .with_quantity("TA", kelvin, 320.0)
                .unwrap()
                .with_quantity("TB", kelvin, 320.0)
                .unwrap(),
            TemperatureContactCoordinates::TwoSided(["TA".into(), "TB".into()]),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
        assert_fast_matches_slow(
            &side_b_law,
            &[
                (250.0, 280.0),
                (450.0, 430.0),
                (333.3, 345.0),
                (300.0, 387.25),
                (249.0, 320.0), // TA out of validity
                (300.0, 431.0), // TB out of validity
                (300.0, -5.0),
            ],
        );

        // Level claim: curve over pressure with temperature validity.
        let pressure_card = make_card(
            PropertyValue::Curve {
                abscissa: "normal_pressure".into(),
                abscissa_dims: fs_qty::Pressure::DIMS,
                knots: vec![(1.0e5, 2.0e-3), (1.0e7, 5.0e-4)],
                dims: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS,
            },
            InterpolationPolicy::LinearInside,
            ValidityDomain::unconstrained()
                .with("T", 270.0, 420.0)
                .with("normal_pressure", 1.0e5, 1.0e7),
        );
        let level_law = TraceResistanceLaw::bind(
            "pressure-level",
            &pressure_card,
            &QueryPoint::new()
                .with("T", 300.0)
                .unwrap()
                .with("normal_pressure", 2.0e6)
                .unwrap(),
            TemperatureContactCoordinates::Mean("T".into()),
            SelectionPolicy::SingleClaimOnly,
        )
        .unwrap();
        assert_fast_matches_slow(
            &level_law,
            &[
                (270.0, 270.0),
                (305.0, 290.0),
                (420.0, 420.0),
                (269.0, 270.0),
                (421.0, 420.0),
                (0.0, 300.0),
            ],
        );
    }
}
