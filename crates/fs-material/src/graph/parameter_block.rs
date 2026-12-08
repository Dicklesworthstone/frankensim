//! Card-backed component parameter blocks with provenance receipts, validity
//! domains, explicit uncertainty reporting, live re-evaluation, and model-card
//! bridging into [`crate::graph::LawRegistry`] (bead
//! `frankensim-rc-1109-root-3gc12.11.4`, Do 2).

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::ContentHash;
use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimId, ClaimSet, ConstitutiveModelCard, InitialStatePolicy, InterfaceSystemCard,
    InterpolationPolicy, LawId, LawParameter, MaterialCard, PropertyUsageReceipt, PropertyValue,
    Provenance, QueryPoint, UncertaintyModel,
};
use fs_qty::Dims;

use crate::graph::GraphError;
use crate::state_point::{
    MaterialPropertySelection, MaterialStatePointError, ResolvedScalarProperty,
    ScalarAdmissibility, ScalarPropertyRequirement, resolve_interface_state_point,
    resolve_material_state_point,
};

/// One source-resolved component parameter carrying its value, units, curve
/// knots (when backed by a tabulated curve), analytic axis sensitivity,
/// validity domain, uncertainty model, and complete `fs-matdb` usage receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedParameter {
    /// Source property name.
    pub property: String,
    /// Evaluated canonical SI value at the lowering or live query point.
    pub value_si: f64,
    /// Canonical SI dimensions of the resolved scalar.
    pub dims: Dims,
    /// Uncertainty model inherited from the selected source claim.
    pub uncertainty: UncertaintyModel,
    /// Explicit flag set whenever `uncertainty == UncertaintyModel::Unstated`.
    pub uncertainty_unstated: bool,
    /// Identifier of the selected claim within the source card.
    pub claim_id: ClaimId,
    /// Complete usage receipt emitted by `fs-matdb`.
    pub receipt: PropertyUsageReceipt,
    /// Validity domain of the selected source claim.
    pub validity: ValidityDomain,
    /// Tabulated `(abscissa_name, knots)` when the selected claim is a curve.
    pub curve_knots: Option<(String, Vec<(f64, f64)>)>,
    /// Analytic local sensitivity `d(value_si)/d(axis)` at the evaluated point.
    pub axis_sensitivity: BTreeMap<String, f64>,
}

impl ResolvedParameter {
    /// Convert a stated [`UncertaintyModel`] into a canonical symmetric SI
    /// `(half_width_si, confidence)` pair, or return `None` when the claim's
    /// uncertainty is [`UncertaintyModel::Unstated`].
    #[must_use]
    pub fn uncertainty_half_width_si(&self) -> Option<(f64, f64)> {
        match self.uncertainty {
            UncertaintyModel::Unstated => None,
            UncertaintyModel::HalfWidth {
                half_width,
                confidence,
            } => Some((half_width, confidence)),
            UncertaintyModel::RelativeHalfWidth {
                fraction,
                confidence,
            } => Some((fraction * self.value_si.abs(), confidence)),
        }
    }
}

/// Pre-compiled zero-allocation single-axis evaluator for an unambiguous
/// scalar or piecewise-linear curve property resolved by
/// [`ComponentParameterBlock`].
///
/// Evaluates `(value_si, d_value_d_axis)` bit-identically to
/// [`ComponentParameterBlock::refresh_material`] inside the claim's validity
/// domain and knot span, returning `None` on any out-of-domain, non-finite, or
/// unadmitted input so callers fall back verbatim to `refresh_material` for the
/// exact owner refusal.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveAxisCurve {
    axis_bounds: Option<(f64, f64)>,
    admissibility: ScalarAdmissibility,
    kind: LiveAxisKind,
}

#[derive(Debug, Clone, PartialEq)]
enum LiveAxisKind {
    Constant(f64),
    LinearCurve(Vec<(f64, f64)>),
}

impl LiveAxisCurve {
    /// Evaluate `(value_si, d_value_d_axis)` at `x` with zero heap allocations.
    ///
    /// Returns `None` whenever `x` leaves the validity bounds or knot span, or
    /// the resulting value fails admissibility or finiteness.
    #[must_use]
    pub fn evaluate(&self, x: f64) -> Option<(f64, f64)> {
        if !x.is_finite() {
            return None;
        }
        if let Some((lo, hi)) = self.axis_bounds
            && !(x >= lo && x <= hi)
        {
            return None;
        }
        let (value, slope) = match &self.kind {
            LiveAxisKind::Constant(v) => (*v, 0.0),
            LiveAxisKind::LinearCurve(knots) => {
                let first = knots[0].0;
                let last = knots[knots.len() - 1].0;
                if x < first || x > last {
                    return None;
                }
                let idx = knots.partition_point(|&(kx, _)| kx < x);
                let value = if idx < knots.len() && knots[idx].0.to_bits() == x.to_bits() {
                    knots[idx].1
                } else if idx == 0 || idx >= knots.len() {
                    return None;
                } else {
                    let (x0, y0) = knots[idx - 1];
                    let (x1, y1) = knots[idx];
                    let t = (x - x0) / (x1 - x0);
                    y0 + t * (y1 - y0)
                };
                let slope = piecewise_linear_slope(knots, x).unwrap_or(0.0);
                (value, slope)
            }
        };
        let admitted = value.is_finite()
            && slope.is_finite()
            && match self.admissibility {
                ScalarAdmissibility::Finite => true,
                ScalarAdmissibility::StrictlyPositive => value > 0.0,
                ScalarAdmissibility::NonNegative => value >= 0.0,
                ScalarAdmissibility::OpenInterval { lower, upper } => {
                    lower < value && value < upper
                }
            };
        admitted.then_some((value, slope))
    }
}

/// Complete provenance-bearing parameter block lowered for one Component from
/// either a [`MaterialCard`] or an [`InterfaceSystemCard`].
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentParameterBlock {
    /// Component identifier in the enclosing system or assembly.
    pub component_id: String,
    /// Content hash of the source material or interface card.
    pub source_card_hash: ContentHash,
    /// Query point at which the parameter block was evaluated.
    pub query_point: QueryPoint,
    /// Original property requirements retained for live state re-evaluation.
    requirements: Vec<ScalarPropertyRequirement>,
    /// Resolved parameters keyed by property name.
    pub parameters: BTreeMap<String, ResolvedParameter>,
    /// Conservative intersection of every resolved claim's validity domain.
    pub common_validity: ValidityDomain,
    /// True if any resolved parameter has `UncertaintyModel::Unstated`.
    pub has_unstated_uncertainty: bool,
    /// Sorted list of property names whose source uncertainty is `Unstated`.
    pub unstated_properties: Vec<String>,
}

impl ComponentParameterBlock {
    /// Lower a component parameter block from an immutable [`MaterialCard`].
    ///
    /// # Errors
    /// Returns [`MaterialStatePointError`] if any required property is missing,
    /// ambiguous, dimensionally incompatible, or out of domain at `point`.
    pub fn from_material_card(
        component_id: impl Into<String>,
        card: &MaterialCard,
        point: &QueryPoint,
        requirements: &[ScalarPropertyRequirement],
        selection: MaterialPropertySelection,
    ) -> Result<Self, MaterialStatePointError> {
        let resolved = resolve_material_state_point(card, point, requirements, selection)?;
        assemble_block(
            component_id.into(),
            card.content_hash(),
            point.clone(),
            requirements,
            resolved.properties(),
            card.claims(),
        )
    }

    /// Lower a component parameter block from an immutable [`InterfaceSystemCard`].
    ///
    /// # Errors
    /// Returns [`MaterialStatePointError`] if any required property is missing,
    /// ambiguous, dimensionally incompatible, or out of domain at `point`.
    pub fn from_interface_card(
        component_id: impl Into<String>,
        card: &InterfaceSystemCard,
        point: &QueryPoint,
        requirements: &[ScalarPropertyRequirement],
        selection: MaterialPropertySelection,
    ) -> Result<Self, MaterialStatePointError> {
        let resolved = resolve_interface_state_point(card, point, requirements, selection)?;
        assemble_block(
            component_id.into(),
            card.content_hash(),
            point.clone(),
            requirements,
            resolved.properties(),
            card.claims(),
        )
    }

    /// Re-evaluate every parameter in this block at a live material port state.
    /// Leaving any claim's validity domain returns a typed refusal rather than
    /// extrapolating.
    ///
    /// # Errors
    /// Refuses if `card` does not match `source_card_hash` or if any property
    /// leaves its validity domain at `live_point`.
    pub fn refresh_material(
        &self,
        card: &MaterialCard,
        live_point: &QueryPoint,
        selection: MaterialPropertySelection,
    ) -> Result<Self, MaterialStatePointError> {
        if card.content_hash() != self.source_card_hash {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "component parameter block refresh requires the original material card",
            });
        }
        Self::from_material_card(
            self.component_id.clone(),
            card,
            live_point,
            &self.requirements,
            selection,
        )
    }

    /// Re-evaluate every parameter in this block at a live interface port state.
    ///
    /// # Errors
    /// Refuses if `card` does not match `source_card_hash` or if any property
    /// leaves its validity domain at `live_point`.
    pub fn refresh_interface(
        &self,
        card: &InterfaceSystemCard,
        live_point: &QueryPoint,
        selection: MaterialPropertySelection,
    ) -> Result<Self, MaterialStatePointError> {
        if card.content_hash() != self.source_card_hash {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "component parameter block refresh requires the original interface card",
            });
        }
        Self::from_interface_card(
            self.component_id.clone(),
            card,
            live_point,
            &self.requirements,
            selection,
        )
    }

    /// Lookup one resolved parameter by property name.
    #[must_use]
    pub fn parameter(&self, property: &str) -> Option<&ResolvedParameter> {
        self.parameters.get(property)
    }

    /// Compile a zero-allocation single-axis evaluator for `property` along
    /// `axis` when `card` and `selection` guarantee the selected claim remains
    /// unique and unambiguous across its validity domain (all other axes held
    /// at `self.query_point`).
    ///
    /// Returns `None` for multi-claim unpinned properties, 2-D surfaces,
    /// tabulated-only curves, or any condition that requires full
    /// [`Self::refresh_material`] dispatch.
    #[must_use]
    pub fn prepare_live_axis(
        &self,
        card: &MaterialCard,
        property: &str,
        axis: &str,
        selection: &MaterialPropertySelection,
    ) -> Option<LiveAxisCurve> {
        if card.content_hash() != self.source_card_hash {
            return None;
        }
        if !self.query_point.axes().contains_key(axis) {
            return None;
        }
        let param = self.parameters.get(property)?;
        let req = self.requirements.iter().find(|r| r.name() == property)?;
        let claim = card.claims().claim(param.claim_id)?;
        let pinned = match selection {
            MaterialPropertySelection::PinnedByProperty(pins) => {
                pins.iter().any(|(n, id)| n == property && *id == param.claim_id)
            }
            MaterialPropertySelection::SingleClaimOnly
            | MaterialPropertySelection::PreferObservationBacked => {
                card.claims().claims_for(property).len() == 1
            }
        };
        if !pinned {
            return None;
        }
        let axis_bounds = claim.validity.bounds().get(axis).copied();
        let kind = match (&claim.value, claim.interpolation) {
            (
                PropertyValue::Scalar { value, .. },
                InterpolationPolicy::ConstantWithinValidity,
            ) if value.is_finite() => LiveAxisKind::Constant(*value),
            (
                PropertyValue::Curve {
                    abscissa, knots, ..
                },
                InterpolationPolicy::LinearInside,
            ) if abscissa == axis
                && knots.len() >= 2
                && knots.windows(2).all(|w| {
                    w[0].0.is_finite()
                        && w[1].0.is_finite()
                        && w[0].0 < w[1].0
                        && w[0].1.is_finite()
                        && w[1].1.is_finite()
                }) =>
            {
                LiveAxisKind::LinearCurve(knots.clone())
            }
            _ => return None,
        };
        Some(LiveAxisCurve {
            axis_bounds,
            admissibility: req.admissibility(),
            kind,
        })
    }

    /// Return the symmetric SI `(half_width_si, confidence)` for one parameter,
    /// or `None` if absent or [`UncertaintyModel::Unstated`].
    #[must_use]
    pub fn uncertainty_half_width_si(&self, property: &str) -> Option<(f64, f64)> {
        self.parameters
            .get(property)
            .and_then(ResolvedParameter::uncertainty_half_width_si)
    }

    /// Deterministic property-ordered content hashes of every claim receipt.
    #[must_use]
    pub fn receipt_hashes(&self) -> Vec<ContentHash> {
        self.parameters
            .values()
            .map(|p| p.receipt.content_hash())
            .collect()
    }

    /// Construct a validated [`ConstitutiveModelCard`] ready for
    /// [`crate::graph::LawRegistry::instantiate`], carrying the mapped resolved
    /// scalar parameters, explicit `extra_parameters`, intersected validity
    /// domain, and deduplicated source hashes from every parameter receipt.
    ///
    /// # Errors
    /// Returns [`GraphError::MissingParameter`] if a mapped property is absent
    /// from this block, or [`GraphError::Card`] if card validation fails.
    pub fn build_model_card(
        &self,
        law: LawId,
        law_version: u32,
        param_mapping: &[(&str, &str)],
        extra_parameters: BTreeMap<String, LawParameter>,
        provenance: Provenance,
    ) -> Result<ConstitutiveModelCard, GraphError> {
        let mut parameters = extra_parameters;
        let mut source_set = BTreeSet::new();
        source_set.insert(self.source_card_hash);

        for &(property_name, model_param_name) in param_mapping {
            let resolved =
                self.parameters
                    .get(property_name)
                    .ok_or_else(|| GraphError::MissingParameter {
                        law: law.0.clone(),
                        parameter: property_name.to_string(),
                    })?;
            parameters.insert(
                model_param_name.to_string(),
                LawParameter {
                    value: resolved.value_si,
                    dims: resolved.dims,
                },
            );
            for &hash in &resolved.receipt.source_hashes {
                source_set.insert(hash);
            }
        }

        let card = ConstitutiveModelCard {
            law,
            law_version,
            parameters,
            state_schema_version: 1,
            initial_state: InitialStatePolicy::ZeroInternalState,
            validity: self.common_validity.clone(),
            sources: source_set.into_iter().collect(),
            provenance,
        };
        card.validate()?;
        Ok(card)
    }
}

fn assemble_block(
    component_id: String,
    source_card_hash: ContentHash,
    query_point: QueryPoint,
    requirements: &[ScalarPropertyRequirement],
    resolved_props: &[ResolvedScalarProperty],
    claims: &ClaimSet,
) -> Result<ComponentParameterBlock, MaterialStatePointError> {
    let mut parameters = BTreeMap::new();
    let mut unstated_properties = Vec::new();
    let mut common_validity: Option<ValidityDomain> = None;

    for prop in resolved_props {
        let answer = prop.answer();
        let receipt = answer.receipt.clone();
        let claim_id = receipt.selected;
        let sample = &answer.evidence.value;
        let uncertainty = sample.uncertainty.clone();
        let uncertainty_unstated = matches!(uncertainty, UncertaintyModel::Unstated);
        let property = receipt.property.clone();
        if uncertainty_unstated {
            unstated_properties.push(property.clone());
        }

        let claim = claims
            .claim(claim_id)
            .ok_or(MaterialStatePointError::InvalidDerived {
                quantity: "selected claim missing from source card",
            })?;
        let validity = claim.validity.clone();
        common_validity = Some(match common_validity {
            Some(existing) => existing.intersect(&validity),
            None => validity.clone(),
        });

        let (curve_knots, axis_sensitivity) = extract_curve_and_sensitivity(
            &claim.value,
            claim.interpolation,
            &query_point,
            &validity,
        );

        let entry = ResolvedParameter {
            property: property.clone(),
            value_si: sample.value,
            dims: sample.dims,
            uncertainty,
            uncertainty_unstated,
            claim_id,
            receipt,
            validity,
            curve_knots,
            axis_sensitivity,
        };
        if parameters.insert(property, entry).is_some() {
            return Err(MaterialStatePointError::InvalidDerived {
                quantity: "duplicate property name in component parameter block",
            });
        }
    }

    unstated_properties.sort();
    let has_unstated_uncertainty = !unstated_properties.is_empty();
    Ok(ComponentParameterBlock {
        component_id,
        source_card_hash,
        query_point,
        requirements: requirements.to_vec(),
        parameters,
        common_validity: common_validity.unwrap_or_default(),
        has_unstated_uncertainty,
        unstated_properties,
    })
}

type CurveKnots = (String, Vec<(f64, f64)>);
type SensitivityMap = BTreeMap<String, f64>;

fn extract_curve_and_sensitivity(
    value: &PropertyValue,
    interpolation: InterpolationPolicy,
    point: &QueryPoint,
    validity: &ValidityDomain,
) -> (Option<CurveKnots>, SensitivityMap) {
    let mut sensitivity = BTreeMap::new();
    match value {
        PropertyValue::Scalar { .. } => {
            for axis in validity.bounds().keys() {
                sensitivity.insert(axis.clone(), 0.0);
            }
            (None, sensitivity)
        }
        PropertyValue::Curve {
            abscissa, knots, ..
        } => {
            if matches!(interpolation, InterpolationPolicy::LinearInside)
                && knots.len() >= 2
                && let Some(&x) = point.axes().get(abscissa)
                && let Some(slope) = piecewise_linear_slope(knots, x)
            {
                sensitivity.insert(abscissa.clone(), slope);
            }
            (Some((abscissa.clone(), knots.clone())), sensitivity)
        }
        PropertyValue::Surface2D { .. } => (None, sensitivity),
    }
}

fn piecewise_linear_slope(knots: &[(f64, f64)], x: f64) -> Option<f64> {
    if knots.len() < 2 || !x.is_finite() {
        return None;
    }
    for pair in knots.windows(2) {
        let (x0, y0) = pair[0];
        let (x1, y1) = pair[1];
        if x >= x0 && x <= x1 && x1 > x0 {
            let slope = (y1 - y0) / (x1 - x0);
            return slope.is_finite().then_some(slope);
        }
    }
    None
}
