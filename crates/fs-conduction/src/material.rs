//! Conductivity models, and the receipt discipline that makes property
//! provenance travel with the solve.
//!
//! # Why a SAMPLED table and not a live query per element
//!
//! `fs-matdb` answers one query at one point and hands back a
//! [`PropertyUsageReceipt`] describing exactly which claims were
//! considered, which was selected under which policy, and how it was
//! evaluated. Querying per element per Newton iteration would produce a
//! receipt volume nobody can audit and would make the receipt set a
//! function of the iteration path.
//!
//! So a [`ConductivityTable`] is built ONCE from a DECLARED temperature
//! grid augmented with every source temperature knot and crossed surface-cell
//! edge at fixed nonthermal context. Every canonical query receipt is retained.
//! The solve then reads the table:
//!
//! - the KNOT VALUES are matdb's claim, and each carries its receipt;
//! - values BETWEEN knots preserve the selected source's continuous scalar
//!   or piecewise-linear law. Discrete-only support and source switching refuse.
//!
//! Outside the sampled span the table REFUSES
//! ([`crate::ConductionError::OutsideTemperatureSpan`]). Extrapolating
//! material data is exactly the move that turns a solve into a confident
//! wrong answer, so it is not available.

use fs_matdb::{
    ClaimId, ClaimSelection, ClaimSet, PCB_HOMOGENIZATION_SCHEMA_VERSION,
    PcbHomogenizedConductivity, PropertyKey, PropertyUsageReceipt, PropertyValue, QueryPoint,
    SelectionPolicy,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};

use crate::ConductionError;

mod p1;
pub(crate) use p1::{ElementConductivity, integrate_caloric_path, integrate_scalar_path};

/// SI exponents (m, kg, s, K, A, mol) of a thermal conductivity,
/// W/(m·K) = kg·m·s⁻³·K⁻¹.
pub const CONDUCTIVITY_DIMS: Dims = Dims([1, 1, -3, -1, 0, 0]);

/// The temperature axis used by the single-axis convenience constructors.
/// Source packs with another axis or additional state coordinates use the
/// explicit query-point constructors instead.
pub const TEMPERATURE_AXIS: &str = "T";

/// Caller-declared conductivity multiplier linear in liquid **mass** fraction.
///
/// The enthalpy transport owner evaluates this law at the mean of a
/// tetrahedron's nodal liquid mass fractions and multiplies its existing
/// volume-averaged conductivity tensor over the P1 temperature field. This is an explicit
/// phenomenological law, not an inferred volume-fraction mixture rule or a
/// replacement for the base tensor's temperature dependence and provenance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiquidMassFractionConductivity {
    law: fs_material::phase::conductivity::LiquidMassFractionConductivity,
}

impl LiquidMassFractionConductivity {
    /// Declare finite, strictly positive dimensionless endpoint multipliers.
    /// Equal endpoints give a constant multiplier, including the identity law
    /// `(1, 1)`. No source authority is inferred from these supplied values.
    pub fn declared(
        solid_multiplier: f64,
        liquid_multiplier: f64,
    ) -> Result<Self, ConductionError> {
        fs_material::phase::conductivity::LiquidMassFractionConductivity::declared(
            solid_multiplier,
            liquid_multiplier,
        )
        .map(Self::from)
        .map_err(|error| ConductionError::Conductivity {
            what: error.to_string(),
        })
    }

    /// Multiplier at zero liquid mass fraction.
    #[must_use]
    pub const fn solid_multiplier(self) -> f64 {
        self.law.solid_multiplier()
    }

    /// Multiplier at unit liquid mass fraction.
    #[must_use]
    pub const fn liquid_multiplier(self) -> f64 {
        self.law.liquid_multiplier()
    }

    /// Exact derivative with respect to the declared liquid mass coordinate.
    #[must_use]
    pub fn derivative(self) -> f64 {
        self.law.derivative()
    }

    /// Evaluate within `[0, 1]`, without extrapolation or clipping.
    pub fn multiplier_at(self, liquid_mass_fraction: f64) -> Result<f64, ConductionError> {
        self.law
            .multiplier_at(liquid_mass_fraction)
            .map_err(|error| ConductionError::Conductivity {
                what: error.to_string(),
            })
    }

    /// The same constitutive law for flowing thermal consumers. This wrapper
    /// retains the existing FEM public error type and endpoint arithmetic.
    #[must_use]
    pub const fn material_law(
        self,
    ) -> fs_material::phase::conductivity::LiquidMassFractionConductivity {
        self.law
    }
}

impl From<fs_material::phase::conductivity::LiquidMassFractionConductivity>
    for LiquidMassFractionConductivity
{
    fn from(law: fs_material::phase::conductivity::LiquidMassFractionConductivity) -> Self {
        Self { law }
    }
}

/// Where a conductivity number came from. A model is never silently
/// provenance-free: a declared constant SAYS it is declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvenanceClass {
    /// Every knot value came from an `fs-matdb` query and its receipt is
    /// retained.
    MatdbReceipts,
    /// The value was supplied inline by the caller. There is no material
    /// provenance and this crate does not invent any.
    Declared,
}

impl ProvenanceClass {
    /// A stable tag for receipts and structured logs.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            ProvenanceClass::MatdbReceipts => "matdb-receipts",
            ProvenanceClass::Declared => "declared",
        }
    }
}

/// The temperature interval a model is usable over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TemperatureSpan {
    /// The model has no temperature dependence, so every temperature is
    /// admissible.
    Unbounded,
    /// Sampled over `[low, high]` K; outside it the model refuses.
    Sampled {
        /// Lowest sampled temperature, K.
        low: f64,
        /// Highest sampled temperature, K.
        high: f64,
    },
}

impl TemperatureSpan {
    /// Refuse a temperature outside the span.
    ///
    /// # Errors
    /// [`ConductionError::OutsideTemperatureSpan`].
    pub fn check(self, temperature: f64) -> Result<(), ConductionError> {
        match self {
            TemperatureSpan::Unbounded => Ok(()),
            TemperatureSpan::Sampled { low, high } => {
                if temperature >= low && temperature <= high {
                    Ok(())
                } else {
                    Err(ConductionError::OutsideTemperatureSpan {
                        temperature,
                        low,
                        high,
                    })
                }
            }
        }
    }

    /// Intersection of two spans (the composition law: never wider).
    #[must_use]
    pub fn intersect(self, other: TemperatureSpan) -> TemperatureSpan {
        match (self, other) {
            (TemperatureSpan::Unbounded, s) | (s, TemperatureSpan::Unbounded) => s,
            (
                TemperatureSpan::Sampled { low: a, high: b },
                TemperatureSpan::Sampled { low: c, high: d },
            ) => TemperatureSpan::Sampled {
                low: a.max(c),
                high: b.min(d),
            },
        }
    }
}

/// One scalar conductivity component as a function of temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductivityTable {
    property: String,
    knots: Vec<(f64, f64)>,
    receipts: Vec<PropertyUsageReceipt>,
    provenance: ProvenanceClass,
}

impl ConductivityTable {
    /// A caller-declared constant. Carries NO material provenance and
    /// says so ([`ProvenanceClass::Declared`]).
    ///
    /// # Errors
    /// [`ConductionError::Conductivity`] for a non-finite or
    /// non-positive value.
    pub fn declared(value: f64) -> Result<ConductivityTable, ConductionError> {
        if !(value.is_finite() && value > 0.0) {
            return Err(ConductionError::Conductivity {
                what: format!("declared conductivity {value} must be finite and positive"),
            });
        }
        Ok(ConductivityTable {
            property: "declared".to_string(),
            knots: vec![(0.0, value)],
            receipts: Vec::new(),
            provenance: ProvenanceClass::Declared,
        })
    }

    /// A caller-declared `k(T)` curve. Carries NO material provenance
    /// ([`ProvenanceClass::Declared`]) and is usable only inside
    /// `[knots.first().0, knots.last().0]`.
    ///
    /// # Errors
    /// [`ConductionError::Conductivity`] for fewer than two knots,
    /// a non-increasing abscissa, or a non-positive conductivity.
    pub fn declared_curve(knots: Vec<(f64, f64)>) -> Result<ConductivityTable, ConductionError> {
        if knots.len() < 2 {
            return Err(ConductionError::Conductivity {
                what: format!(
                    "a declared curve needs at least two knots, got {}",
                    knots.len()
                ),
            });
        }
        for w in knots.windows(2) {
            if !(w[0].0.is_finite() && w[1].0.is_finite() && w[0].0 < w[1].0) {
                return Err(ConductionError::Conductivity {
                    what: "curve abscissae must be finite and strictly increasing".to_string(),
                });
            }
        }
        for &(t, k) in &knots {
            if !(k.is_finite() && k > 0.0) {
                return Err(ConductionError::Conductivity {
                    what: format!("declared conductivity {k} at T = {t} K must be positive"),
                });
            }
        }
        Ok(ConductivityTable {
            property: "declared-curve".to_string(),
            knots,
            receipts: Vec::new(),
            provenance: ProvenanceClass::Declared,
        })
    }

    /// Sample an `fs-matdb` property over a declared temperature grid,
    /// retaining one receipt per grid point and any added source temperature knot.
    /// One selected claim must continuously support the entire span.
    ///
    /// # Errors
    /// [`ConductionError::Conductivity`] for a malformed grid;
    /// [`ConductionError::MaterialQuery`] wrapping any upstream matdb
    /// refusal (unknown property, out of validity, ambiguous selection);
    /// [`ConductionError::Dimensions`] when the answered sample does not
    /// carry [`CONDUCTIVITY_DIMS`].
    pub fn from_claims(
        claims: &ClaimSet,
        property: &str,
        grid: &[f64],
        policy: SelectionPolicy,
    ) -> Result<ConductivityTable, ConductionError> {
        Self::from_claims_selected(claims, property, grid, ClaimSelection::Policy(policy), None)
    }

    /// Sample one explicitly pinned `fs-matdb` claim over a declared
    /// temperature grid, retaining the pinned-query receipt at every knot.
    ///
    /// This is the conductivity counterpart of the project schema's explicit
    /// `:claim` field. A pin never widens validity: an unknown or out-of-domain
    /// claim still refuses through [`ConductionError::MaterialQuery`].
    ///
    /// # Errors
    /// The same refusals as [`Self::from_claims`], plus the upstream pinned
    /// claim refusals.
    pub fn from_claims_pinned(
        claims: &ClaimSet,
        property: &str,
        grid: &[f64],
        pinned: ClaimId,
    ) -> Result<ConductivityTable, ConductionError> {
        Self::from_claims_selected(claims, property, grid, ClaimSelection::Pinned(pinned), None)
    }

    /// Preserve an explicitly global constant source law as a constant table.
    ///
    /// This is a separate constructor from temperature-grid sampling: the
    /// pinned claim must itself be a scalar with `ConstantWithinValidity`
    /// interpolation and a completely unconstrained validity domain. A flat
    /// sampled curve or a finite validity interval never supplies that fact.
    /// The exact pinned query receipt is retained; no source authority is
    /// inferred from the returned table's unbounded temperature span.
    ///
    /// This permits continuum verification of a nominal constant-coefficient
    /// model without treating a sampled field's extrema as a continuum
    /// temperature-range proof. Existing sampled tables remain unchanged.
    ///
    /// # Errors
    /// Invalid query temperature, absent or non-global/nonconstant claim,
    /// query refusal, incompatible dimensions, or nonpositive conductivity.
    pub fn from_unbounded_constant_claim(
        claims: &ClaimSet,
        property: &str,
        temperature: f64,
        pinned: ClaimId,
    ) -> Result<ConductivityTable, ConductionError> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(ConductionError::Conductivity {
                what: "constant source query requires a positive finite kelvin temperature".into(),
            });
        }
        let claim = claims
            .claim(pinned)
            .ok_or_else(|| ConductionError::Conductivity {
                what: "the pinned global constant conductivity claim is absent".into(),
            })?;
        if !matches!(claim.value, PropertyValue::Scalar { .. })
            || claim.interpolation != fs_matdb::InterpolationPolicy::ConstantWithinValidity
            || !claim.validity.bounds().is_empty()
            || claim.validity.has_typed_axes()
        {
            return Err(ConductionError::Conductivity {
                what: "global constant conductivity requires a scalar ConstantWithinValidity claim with explicitly unconstrained validity; finite spans and sampled curves need a continuum temperature-range proof".into(),
            });
        }
        let query_error = |error: String| ConductionError::MaterialQuery {
            property: property.to_string(),
            temperature,
            upstream: error,
        };
        let point = QueryPoint::new()
            .with(TEMPERATURE_AXIS, temperature)
            .map_err(|error| query_error(error.to_string()))?;
        let answer = claims
            .query_pinned(property, &point, pinned)
            .map_err(|error| query_error(error.to_string()))?;
        let sample = &answer.evidence.value;
        if sample.dims != CONDUCTIVITY_DIMS {
            return Err(ConductionError::Dimensions {
                context: format!("global constant conductivity {property:?}"),
                expected: CONDUCTIVITY_DIMS.0,
                found: sample.dims.0,
            });
        }
        if !sample.value.is_finite() || sample.value <= 0.0 {
            return Err(ConductionError::Conductivity {
                what: "global constant conductivity must be finite and positive".into(),
            });
        }
        Ok(Self {
            property: property.to_string(),
            knots: vec![(temperature, sample.value)],
            receipts: vec![answer.receipt],
            provenance: ProvenanceClass::MatdbReceipts,
        })
    }

    /// Sample an exact property key at fully declared source query points,
    /// preserving the property's kind and every coordinate descriptor.
    ///
    /// `temperature_axis` explicitly identifies the absolute-temperature
    /// coordinate in kelvin. All other coordinates and their descriptors must
    /// remain fixed: this table models only `k(T)`, not a changing pressure,
    /// moisture or process state. Axis aliases and source conditions are never
    /// inferred. The canonical material source line retains every curve knot
    /// and crossed surface-cell edge. Caller-added samples pin that admitted
    /// claim, so interpolation preserves one continuously supported source
    /// law throughout the requested span.
    ///
    /// # Errors
    /// The refusals of [`Self::from_claims`], plus a missing temperature axis,
    /// a non-temperature descriptor or changing non-temperature context.
    pub fn from_claims_at_query_points(
        claims: &ClaimSet,
        property: &PropertyKey,
        temperature_axis: &str,
        points: &[QueryPoint],
        policy: SelectionPolicy,
    ) -> Result<Self, ConductionError> {
        Self::from_query_points_selected(
            claims,
            property,
            temperature_axis,
            points,
            ClaimSelection::Policy(policy),
        )
    }

    /// Sample a pinned claim at fully declared source query points.
    ///
    /// # Errors
    /// The same context and grid refusals as
    /// [`Self::from_claims_at_query_points`], and upstream pinned-claim refusals.
    pub fn from_claims_pinned_at_query_points(
        claims: &ClaimSet,
        property: &PropertyKey,
        temperature_axis: &str,
        points: &[QueryPoint],
        pinned: ClaimId,
    ) -> Result<Self, ConductionError> {
        Self::from_query_points_selected(
            claims,
            property,
            temperature_axis,
            points,
            ClaimSelection::Pinned(pinned),
        )
    }

    fn from_query_points_selected(
        claims: &ClaimSet,
        property: &PropertyKey,
        temperature_axis: &str,
        points: &[QueryPoint],
        selection: ClaimSelection,
    ) -> Result<Self, ConductionError> {
        let conductivity = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::ThermalConductivity,
            ValueForm::Static,
        ));
        if property.quantity() != conductivity
            && property.quantity() != QuantitySpec::dimensional(CONDUCTIVITY_DIMS)
        {
            return Err(ConductionError::Conductivity {
                what:
                    "the property key must declare static thermal conductivity or its SI dimensions"
                        .to_string(),
            });
        }
        let absolute = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::AbsoluteTemperature,
            ValueForm::Static,
        ));
        let mut grid = Vec::with_capacity(points.len());
        for point in points {
            let temperature = point.axes().get(temperature_axis).copied().ok_or_else(|| {
                ConductionError::Conductivity {
                    what: format!("query point lacks temperature axis {temperature_axis:?}"),
                }
            })?;
            if temperature <= 0.0
                || point
                    .axis_quantities()
                    .get(temperature_axis)
                    .is_some_and(|quantity| {
                        *quantity != absolute
                            && *quantity != QuantitySpec::dimensional(crate::TEMPERATURE_DIMS)
                    })
            {
                return Err(ConductionError::Conductivity {
                    what: format!(
                        "axis {temperature_axis:?} must be positive absolute temperature in kelvin"
                    ),
                });
            }
            let first = &points[0];
            if point.axis_quantities() != first.axis_quantities()
                || !point
                    .axes()
                    .iter()
                    .filter(|(axis, _)| axis.as_str() != temperature_axis)
                    .eq(first
                        .axes()
                        .iter()
                        .filter(|(axis, _)| axis.as_str() != temperature_axis))
            {
                return Err(ConductionError::Conductivity {
                    what:
                        "non-temperature query context and all axis descriptors must remain fixed"
                            .to_string(),
                });
            }
            grid.push(temperature);
        }
        Self::from_claims_selected(
            claims,
            property.name(),
            &grid,
            selection,
            Some((property, points, temperature_axis)),
        )
    }

    fn from_claims_selected(
        claims: &ClaimSet,
        property: &str,
        grid: &[f64],
        selection: ClaimSelection,
        queries: Option<(&PropertyKey, &[QueryPoint], &str)>,
    ) -> Result<ConductivityTable, ConductionError> {
        if grid.len() < 2 {
            return Err(ConductionError::Conductivity {
                what: format!(
                    "a sampled conductivity table needs at least two grid points, got {}",
                    grid.len()
                ),
            });
        }
        for w in grid.windows(2) {
            if !(w[0].is_finite() && w[1].is_finite() && w[0] < w[1]) {
                return Err(ConductionError::Conductivity {
                    what: "the temperature grid must be finite and strictly increasing".to_string(),
                });
            }
        }
        let temperature_axis = queries.map_or(TEMPERATURE_AXIS, |(_, _, axis)| axis);
        let point_at = |t| {
            queries
                .map_or_else(QueryPoint::new, |(_, points, _)| points[0].clone())
                .with(temperature_axis, t)
                .map_err(|e| ConductionError::MaterialQuery {
                    property: property.to_string(),
                    temperature: t,
                    upstream: e.to_string(),
                })
        };
        let lower = point_at(grid[0])?;
        let upper = point_at(grid[grid.len() - 1])?;
        let key = match queries {
            Some((key, _, _)) => key.clone(),
            None => {
                // Keep the legacy name-only query's dimensional/context
                // refusals, then carry its complete immutable key into the
                // canonical source-line owner. Do not infer a key from a
                // familiar property name or erase semantic source metadata.
                let answer = match selection {
                    ClaimSelection::Policy(policy) => claims.query(property, &lower, policy),
                    ClaimSelection::Pinned(pinned) => claims.query_pinned(property, &lower, pinned),
                }
                .map_err(|error| ConductionError::MaterialQuery {
                    property: property.to_string(),
                    temperature: grid[0],
                    upstream: error.to_string(),
                })?;
                claims
                    .claim(answer.receipt.selected)
                    .expect("query selected an existing immutable claim")
                    .key
                    .clone()
            }
        };
        let line = claims
            .query_line_typed(&key, temperature_axis, &lower, &upper, selection)
            .map_err(|error| ConductionError::MaterialQuery {
                property: property.to_string(),
                temperature: grid[0],
                upstream: format!("continuous temperature support required: {error:?}"),
            })?;
        let selected = line.knots[0].1.receipt.selected;
        if claims
            .claim(selected)
            .expect("source line selected an existing immutable claim")
            .value
            .axes()
            .any(|(axis, dims)| axis == temperature_axis && dims != crate::TEMPERATURE_DIMS)
        {
            return Err(ConductionError::Conductivity {
                what: format!("source axis {temperature_axis:?} must have temperature dimensions"),
            });
        }
        let mut source_grid = grid.to_vec();
        source_grid.extend(line.knots.iter().map(|(temperature, _)| *temperature));
        source_grid.sort_by(f64::total_cmp);
        source_grid.dedup();
        let mut source_answers = line.knots.into_iter().peekable();
        let mut knots = Vec::with_capacity(source_grid.len());
        let mut receipts = Vec::with_capacity(source_grid.len());
        for t in source_grid {
            let answer = if source_answers
                .peek()
                .is_some_and(|(source_t, _)| *source_t == t)
            {
                source_answers
                    .next()
                    .expect("peeked canonical source answer")
                    .1
            } else {
                // The line owner has proved one source over the entire span.
                // Sampling that law more densely must not select a new source.
                claims
                    .query_pinned_typed(&key, &point_at(t)?, selected)
                    .map_err(|error| ConductionError::MaterialQuery {
                        property: property.to_string(),
                        temperature: t,
                        upstream: error.to_string(),
                    })?
            };
            let sample = &answer.evidence.value;
            if sample.dims != CONDUCTIVITY_DIMS {
                return Err(ConductionError::Dimensions {
                    context: format!("fs-matdb property {property:?} at T = {t} K"),
                    expected: CONDUCTIVITY_DIMS.0,
                    found: sample.dims.0,
                });
            }
            if !(sample.value.is_finite() && sample.value > 0.0) {
                return Err(ConductionError::Conductivity {
                    what: format!(
                        "fs-matdb answered {} W/(m K) for {property:?} at T = {t} K; \
                         conduction requires a finite positive conductivity",
                        sample.value
                    ),
                });
            }
            knots.push((t, sample.value));
            receipts.push(answer.receipt);
        }
        Ok(ConductivityTable {
            property: property.to_string(),
            knots,
            receipts,
            provenance: ProvenanceClass::MatdbReceipts,
        })
    }

    /// The property name this table was sampled from (`"declared"` for a
    /// caller-supplied constant).
    #[must_use]
    pub fn property(&self) -> &str {
        &self.property
    }

    /// The retained `fs-matdb` receipts, one per sampled grid point.
    #[must_use]
    pub fn receipts(&self) -> &[PropertyUsageReceipt] {
        &self.receipts
    }

    /// Where the numbers came from.
    #[must_use]
    pub const fn provenance(&self) -> ProvenanceClass {
        self.provenance
    }

    /// The sampled `(T, k)` knots.
    #[must_use]
    pub fn knots(&self) -> &[(f64, f64)] {
        &self.knots
    }

    /// True when the table actually varies with temperature.
    #[must_use]
    pub fn is_temperature_dependent(&self) -> bool {
        self.knots.windows(2).any(|pair| pair[0].1 != pair[1].1)
    }

    /// The temperature interval this table is usable over.
    #[must_use]
    pub fn span(&self) -> TemperatureSpan {
        if self.knots.len() > 1 {
            TemperatureSpan::Sampled {
                low: self.knots[0].0,
                high: self.knots[self.knots.len() - 1].0,
            }
        } else {
            TemperatureSpan::Unbounded
        }
    }

    fn segment(&self, temperature: f64) -> Result<usize, ConductionError> {
        self.span().check(temperature)?;
        // Deterministic tie-break: a temperature landing exactly on an
        // interior knot uses the segment to its RIGHT, so `eval` and
        // `derivative` agree on which linear piece is in force.
        let last = self.knots.len() - 2;
        let mut lo = 0usize;
        let mut hi = last;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if temperature < self.knots[mid + 1].0 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Ok(lo)
    }

    /// `k(T)` by piecewise-linear interpolation between sampled knots.
    ///
    /// # Errors
    /// [`ConductionError::OutsideTemperatureSpan`] outside the sampled
    /// span — this crate never extrapolates material data.
    pub fn eval(&self, temperature: f64) -> Result<f64, ConductionError> {
        if self.knots.len() == 1 {
            return Ok(self.knots[0].1);
        }
        let s = self.segment(temperature)?;
        let (x0, y0) = self.knots[s];
        let (x1, y1) = self.knots[s + 1];
        let w = (temperature - x0) / (x1 - x0);
        Ok(w.mul_add(y1 - y0, y0))
    }

    /// `dk/dT` — the slope of the linear piece in force at `T`.
    ///
    /// # Errors
    /// [`ConductionError::OutsideTemperatureSpan`] outside the span.
    pub fn derivative(&self, temperature: f64) -> Result<f64, ConductionError> {
        if self.knots.len() == 1 {
            return Ok(0.0);
        }
        let s = self.segment(temperature)?;
        let (x0, y0) = self.knots[s];
        let (x1, y1) = self.knots[s + 1];
        Ok((y1 - y0) / (x1 - x0))
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ConductivityKind {
    /// A general constant SPD tensor. An empty receipt list means it was
    /// supplied inline; a PCB homogenization retains every constituent use.
    ConstantTensor {
        tensor: Box<[[f64; 3]; 3]>,
        receipts: Vec<PropertyUsageReceipt>,
    },
    /// Fixed anisotropy with a caller-declared scalar constitutive law.
    ScaledTensor {
        tensor: Box<[[f64; 3]; 3]>,
        scale: Box<ConductivityTable>,
    },
    /// `k(T)·I`.
    Isotropic(Box<ConductivityTable>),
    /// `Σ_i k_i(T)·e_i e_iᵀ` over an orthonormal principal frame.
    Orthotropic {
        axes: Box<[[f64; 3]; 3]>,
        tables: Box<[ConductivityTable; 3]>,
    },
}

/// The conductivity model a solve reads: a symmetric positive-definite
/// 3×3 tensor field that may depend on temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductivityModel {
    kind: ConductivityKind,
}

const ORTHONORMALITY_TOL: f64 = 1e-10;
const SYMMETRY_TOL: f64 = 1e-12;

fn scale_tensor(tensor: &[[f64; 3]; 3], factor: f64) -> Result<[[f64; 3]; 3], ConductionError> {
    let scaled = tensor.map(|row| row.map(|v| v * factor));
    if scaled.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ConductionError::Conductivity {
            what: "scaled tensor has a nonfinite entry".into(),
        });
    }
    Ok(scaled)
}

// The scalar law is piecewise linear; all entry magnitudes attain their
// extrema at knots. Check its two limiting scales in representable arithmetic.
fn check_scaled_span(
    tensor: &[[f64; 3]; 3],
    scale: &ConductivityTable,
) -> Result<(), ConductionError> {
    let (min, max) = scale.knots().iter().fold(
        (f64::INFINITY, 0.0_f64),
        |(lo, hi), &(_, value)| (lo.min(value), hi.max(value)),
    );
    for factor in [1.0, min, max] {
        if !fs_thermal::diffusion::is_spd_3x3(scale_tensor(tensor, factor)?) {
            return Err(ConductionError::Conductivity {
                what: "base tensor or its scaled extremum is not positive definite".into(),
            });
        }
    }
    Ok(())
}

fn check_spd(k: &[[f64; 3]; 3]) -> Result<(), ConductionError> {
    let mut scale = 0.0f64;
    for row in k {
        for &v in row {
            if !v.is_finite() {
                return Err(ConductionError::Conductivity {
                    what: format!("tensor entry {v} is not finite"),
                });
            }
            scale = scale.max(v.abs());
        }
    }
    if scale == 0.0 {
        return Err(ConductionError::Conductivity {
            what: "the conductivity tensor is identically zero".to_string(),
        });
    }
    for (i, row) in k.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if (value - k[j][i]).abs() > SYMMETRY_TOL * scale {
                return Err(ConductionError::Conductivity {
                    what: format!(
                        "the conductivity tensor is not symmetric: k[{i}][{j}] = {value} vs \
                         k[{j}][{i}] = {}",
                        k[j][i]
                    ),
                });
            }
        }
    }
    // Sylvester's criterion on the leading principal minors.
    let m1 = k[0][0];
    let m2 = k[0][0].mul_add(k[1][1], -(k[0][1] * k[1][0]));
    let m3 = k[0][0].mul_add(
        k[1][1].mul_add(k[2][2], -(k[1][2] * k[2][1])),
        -k[0][1].mul_add(
            k[1][0].mul_add(k[2][2], -(k[1][2] * k[2][0])),
            -k[0][2] * k[1][0].mul_add(k[2][1], -(k[1][1] * k[2][0])),
        ),
    );
    if !(m1 > 0.0 && m2 > 0.0 && m3 > 0.0) {
        return Err(ConductionError::Conductivity {
            what: format!(
                "the conductivity tensor is not positive definite (leading principal \
                 minors {m1:e}, {m2:e}, {m3:e} must all be positive)"
            ),
        });
    }
    Ok(())
}

fn check_orthonormal(axes: &[[f64; 3]; 3]) -> Result<(), ConductionError> {
    for i in 0..3 {
        for j in 0..3 {
            let d = axes[i][0].mul_add(
                axes[j][0],
                axes[i][1].mul_add(axes[j][1], axes[i][2] * axes[j][2]),
            );
            let want = if i == j { 1.0 } else { 0.0 };
            if !d.is_finite() || (d - want).abs() > ORTHONORMALITY_TOL {
                return Err(ConductionError::Conductivity {
                    what: format!(
                        "principal axes are not orthonormal: e{i}·e{j} = {d}, expected {want}"
                    ),
                });
            }
        }
    }
    Ok(())
}

impl ConductivityModel {
    /// An isotropic model from one scalar table (declared or sampled).
    #[must_use]
    pub fn isotropic(table: ConductivityTable) -> ConductivityModel {
        ConductivityModel {
            kind: ConductivityKind::Isotropic(Box::new(table)),
        }
    }

    /// A caller-declared constant isotropic conductivity, W/(m·K).
    ///
    /// # Errors
    /// [`ConductionError::Conductivity`] for a non-positive value.
    pub fn isotropic_declared(k: f64) -> Result<ConductivityModel, ConductionError> {
        Ok(ConductivityModel::isotropic(ConductivityTable::declared(
            k,
        )?))
    }

    /// A general constant anisotropic tensor, W/(m·K). Checked symmetric
    /// and positive definite; carries no material provenance.
    ///
    /// # Errors
    /// [`ConductionError::Conductivity`] when the tensor is non-finite,
    /// asymmetric, or not positive definite.
    pub fn constant_tensor(k: [[f64; 3]; 3]) -> Result<ConductivityModel, ConductionError> {
        check_spd(&k)?;
        Ok(ConductivityModel {
            kind: ConductivityKind::ConstantTensor {
                tensor: Box::new(k),
                receipts: Vec::new(),
            },
        })
    }

    /// A constant anisotropic tensor from an admitted PCB homogenization.
    ///
    /// Unlike [`ConductivityModel::constant_tensor`], this adapter retains one
    /// exact `fs-matdb` property-use receipt for every copper/matrix material
    /// use in stack order. Coverage provenance and propagated bounds remain on
    /// the caller-owned [`PcbHomogenizedConductivity`]; the conduction report
    /// claims only receipt-backed nominal conductivity, not uncertainty
    /// propagation through the PDE.
    ///
    /// # Errors
    ///
    /// [`ConductionError::Conductivity`] when the homogenization schema is not
    /// the closed version this adapter knows, when it carries no material
    /// receipts, or when its tensor is non-finite, asymmetric, or not positive
    /// definite.
    pub fn from_pcb_homogenization(
        homogenized: &PcbHomogenizedConductivity,
    ) -> Result<ConductivityModel, ConductionError> {
        Self::from_pcb_homogenization_tensor(homogenized, homogenized.tensor_w_mk())
    }

    /// Construct a constant symmetric conductivity tensor from the conservative
    /// lower-bound principals of an `fs-matdb` PCB homogenization result rotated
    /// in the stackup frame, preserving all constituent property-use receipts.
    ///
    /// # Errors
    ///
    /// [`ConductionError::Conductivity`] when the homogenization schema is not
    /// the closed version this adapter knows, when it carries no material
    /// receipts, or when its tensor is non-finite, asymmetric, or not positive
    /// definite.
    pub fn from_pcb_homogenization_conservative(
        homogenized: &PcbHomogenizedConductivity,
    ) -> Result<ConductivityModel, ConductionError> {
        Self::from_pcb_homogenization_tensor(homogenized, homogenized.conservative_tensor_w_mk())
    }

    /// Construct a constant symmetric conductivity tensor from the propagated
    /// upper-bound principals of an `fs-matdb` PCB homogenization result rotated
    /// in the stackup frame, preserving all constituent property-use receipts.
    ///
    /// # Errors
    ///
    /// [`ConductionError::Conductivity`] when the homogenization schema is not
    /// the closed version this adapter knows, when it carries no material
    /// receipts, or when its tensor is non-finite, asymmetric, or not positive
    /// definite.
    pub fn from_pcb_homogenization_upper(
        homogenized: &PcbHomogenizedConductivity,
    ) -> Result<ConductivityModel, ConductionError> {
        Self::from_pcb_homogenization_tensor(homogenized, homogenized.upper_tensor_w_mk())
    }

    fn from_pcb_homogenization_tensor(
        homogenized: &PcbHomogenizedConductivity,
        tensor: [[f64; 3]; 3],
    ) -> Result<ConductivityModel, ConductionError> {
        if homogenized.schema_version() != PCB_HOMOGENIZATION_SCHEMA_VERSION {
            return Err(ConductionError::Conductivity {
                what: format!(
                    "PCB homogenization schema {} is not the supported schema {}",
                    homogenized.schema_version(),
                    PCB_HOMOGENIZATION_SCHEMA_VERSION
                ),
            });
        }
        let receipts = homogenized
            .material_uses()
            .iter()
            .map(|datum| datum.receipt().clone())
            .collect::<Vec<_>>();
        if receipts.is_empty() {
            return Err(ConductionError::Conductivity {
                what: "PCB homogenization carries no material property-use receipts".to_string(),
            });
        }
        check_spd(&tensor)?;
        Ok(ConductivityModel {
            kind: ConductivityKind::ConstantTensor {
                tensor: Box::new(tensor),
                receipts,
            },
        })
    }

    /// A fixed SPD tensor multiplied by a positive, piecewise-linear scalar law.
    ///
    /// Both the base tensor and scale are caller-declared. The knot coordinates
    /// share the scalar potential of the diffusion operator.
    ///
    /// # Errors
    /// Refuses invalid knots, a non-SPD base, or a scale making the resulting
    /// tensor unrepresentable over the declared domain.
    pub fn declared_scaled_tensor(
        base: [[f64; 3]; 3],
        scale_knots: Vec<(f64, f64)>,
    ) -> Result<Self, ConductionError> {
        let scale = ConductivityTable::declared_curve(scale_knots)?;
        check_scaled_span(&base, &scale)?;
        Ok(Self {
            kind: ConductivityKind::ScaledTensor {
                tensor: Box::new(base),
                scale: Box::new(scale),
            },
        })
    }

    /// An orthotropic model: one table per principal direction, over an
    /// orthonormal frame whose rows are the principal axes.
    ///
    /// # Errors
    /// [`ConductionError::Conductivity`] when the frame is not
    /// orthonormal.
    pub fn orthotropic(
        axes: [[f64; 3]; 3],
        tables: [ConductivityTable; 3],
    ) -> Result<ConductivityModel, ConductionError> {
        check_orthonormal(&axes)?;
        Ok(ConductivityModel {
            kind: ConductivityKind::Orthotropic {
                axes: Box::new(axes),
                tables: Box::new(tables),
            },
        })
    }

    /// Rotate the complete conductivity law by a caller-declared proper rotation.
    ///
    /// Matrix entries use the usual row/column convention:
    /// `K_rotated(T) = rotation * K(T) * rotation^T`. Each principal-axis
    /// vector is multiplied by `rotation`; all principal temperature tables,
    /// source receipts, provenance and support remain unchanged. Isotropic
    /// models are unchanged clones. The rotation creates no new material claim
    /// and does not rotate mesh geometry, boundary conditions or contact laws.
    ///
    /// # Errors
    /// Refuses a nonfinite, nonorthogonal or orientation-reversing matrix.
    /// Orthogonality uses the native principal-frame tolerance. A transformed
    /// tensor/frame that cannot retain its native numerical admission also
    /// refuses rather than publishing an invalid material.
    pub fn rotated(&self, rotation: [[f64; 3]; 3]) -> Result<Self, ConductionError> {
        check_orthonormal(&rotation)?;
        let determinant = rotation[0][0]
            * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
            - rotation[0][1]
                * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
            + rotation[0][2]
                * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0]);
        if !determinant.is_finite() || determinant <= 0.0 {
            return Err(ConductionError::Conductivity {
                what: "material rotation must be proper; reflections are not rotations".into(),
            });
        }
        let rotate = |v: [f64; 3]| {
            rotation.map(|row| row[0].mul_add(v[0], row[1].mul_add(v[1], row[2] * v[2])))
        };
        // First rotate each column, then right-multiply by R^T.
        let rotate_tensor = |tensor: &[[f64; 3]; 3]| {
            let columns: [[f64; 3]; 3] = std::array::from_fn(|j| {
                rotate([tensor[0][j], tensor[1][j], tensor[2][j]])
            });
            std::array::from_fn(|i| rotate([columns[0][i], columns[1][i], columns[2][i]]))
        };
        let mut model = self.clone();
        match &mut model.kind {
            ConductivityKind::ConstantTensor { tensor, .. } => {
                let transformed = rotate_tensor(tensor);
                check_spd(&transformed)?;
                **tensor = transformed;
            }
            ConductivityKind::ScaledTensor { tensor, scale } => {
                let transformed = rotate_tensor(tensor);
                check_scaled_span(&transformed, scale)?;
                **tensor = transformed;
            }
            ConductivityKind::Orthotropic { axes, .. } => {
                let transformed = (**axes).map(rotate);
                check_orthonormal(&transformed)?;
                **axes = transformed;
            }
            ConductivityKind::Isotropic(_) => {}
        }
        Ok(model)
    }

    /// The tensor at a temperature.
    ///
    /// # Errors
    /// [`ConductionError::OutsideTemperatureSpan`] when a table refuses.
    pub fn tensor_at(&self, temperature: f64) -> Result<[[f64; 3]; 3], ConductionError> {
        match &self.kind {
            ConductivityKind::ConstantTensor { tensor, .. } => Ok(**tensor),
            ConductivityKind::ScaledTensor { tensor, scale } => {
                scale_tensor(tensor, scale.eval(temperature)?)
            }
            ConductivityKind::Isotropic(table) => {
                let k = table.eval(temperature)?;
                Ok([[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]])
            }
            ConductivityKind::Orthotropic { axes, tables } => {
                let mut out = [[0.0f64; 3]; 3];
                for (a, table) in axes.iter().zip(tables.iter()) {
                    let k = table.eval(temperature)?;
                    for i in 0..3 {
                        for j in 0..3 {
                            out[i][j] = (k * a[i]).mul_add(a[j], out[i][j]);
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// `dk/dT` as a tensor — the Newton Jacobian's material term.
    ///
    /// # Errors
    /// [`ConductionError::OutsideTemperatureSpan`] when a table refuses.
    pub fn tensor_derivative_at(&self, temperature: f64) -> Result<[[f64; 3]; 3], ConductionError> {
        match &self.kind {
            ConductivityKind::ConstantTensor { .. } => Ok([[0.0f64; 3]; 3]),
            ConductivityKind::ScaledTensor { tensor, scale } => {
                scale_tensor(tensor, scale.derivative(temperature)?)
            }
            ConductivityKind::Isotropic(table) => {
                let d = table.derivative(temperature)?;
                Ok([[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]])
            }
            ConductivityKind::Orthotropic { axes, tables } => {
                let mut out = [[0.0f64; 3]; 3];
                for (a, table) in axes.iter().zip(tables.iter()) {
                    let d = table.derivative(temperature)?;
                    for i in 0..3 {
                        for j in 0..3 {
                            out[i][j] = (d * a[i]).mul_add(a[j], out[i][j]);
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// The one table of an isotropic model, `None` for every other kind.
    #[must_use]
    pub fn isotropic_table(&self) -> Option<&ConductivityTable> {
        match &self.kind {
            ConductivityKind::Isotropic(table) => Some(table),
            _ => None,
        }
    }

    /// True when any component varies with temperature (i.e. the solve
    /// is nonlinear).
    #[must_use]
    pub fn is_temperature_dependent(&self) -> bool {
        match &self.kind {
            ConductivityKind::ConstantTensor { .. } => false,
            ConductivityKind::ScaledTensor { scale: table, .. }
            | ConductivityKind::Isotropic(table) => table.is_temperature_dependent(),
            ConductivityKind::Orthotropic { tables, .. } => tables
                .iter()
                .any(ConductivityTable::is_temperature_dependent),
        }
    }

    /// The temperature interval every component is usable over.
    #[must_use]
    pub fn temperature_span(&self) -> TemperatureSpan {
        match &self.kind {
            ConductivityKind::ConstantTensor { .. } => TemperatureSpan::Unbounded,
            ConductivityKind::ScaledTensor { scale: table, .. }
            | ConductivityKind::Isotropic(table) => table.span(),
            ConductivityKind::Orthotropic { tables, .. } => tables
                .iter()
                .fold(TemperatureSpan::Unbounded, |acc, t| acc.intersect(t.span())),
        }
    }

    /// Every retained `fs-matdb` receipt behind this model, in declared
    /// component order then grid order.
    #[must_use]
    pub fn receipts(&self) -> Vec<&PropertyUsageReceipt> {
        match &self.kind {
            ConductivityKind::ConstantTensor { receipts, .. } => receipts.iter().collect(),
            ConductivityKind::ScaledTensor { .. } => Vec::new(),
            ConductivityKind::Isotropic(table) => table.receipts().iter().collect(),
            ConductivityKind::Orthotropic { tables, .. } => {
                tables.iter().flat_map(|t| t.receipts().iter()).collect()
            }
        }
    }

    /// The model's provenance class: [`ProvenanceClass::MatdbReceipts`]
    /// only when EVERY component carries receipts.
    #[must_use]
    pub fn provenance(&self) -> ProvenanceClass {
        let all_backed = match &self.kind {
            ConductivityKind::ConstantTensor { receipts, .. } => !receipts.is_empty(),
            ConductivityKind::ScaledTensor { .. } => false,
            ConductivityKind::Isotropic(table) => {
                table.provenance() == ProvenanceClass::MatdbReceipts
            }
            ConductivityKind::Orthotropic { tables, .. } => tables
                .iter()
                .all(|t| t.provenance() == ProvenanceClass::MatdbReceipts),
        };
        if all_backed {
            ProvenanceClass::MatdbReceipts
        } else {
            ProvenanceClass::Declared
        }
    }
}

/// Stable constitutive identity. Caller-chosen, unique in one table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialId(pub u32);

/// Checked set of conductivity models keyed by [`MaterialId`].
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialTable {
    models: std::collections::BTreeMap<MaterialId, ConductivityModel>,
}

impl MaterialTable {
    /// Admit a nonempty table with unique ids.
    ///
    /// # Errors
    /// [`ConductionError::MaterialAssignment`] when empty or duplicated.
    pub fn new(
        entries: impl IntoIterator<Item = (MaterialId, ConductivityModel)>,
    ) -> Result<Self, ConductionError> {
        let mut models = std::collections::BTreeMap::new();
        for (id, model) in entries {
            if models.insert(id, model).is_some() {
                return Err(ConductionError::MaterialAssignment {
                    what: format!("duplicate material id {}", id.0),
                    fix: "give each constitutive model a unique MaterialId".to_string(),
                });
            }
        }
        if models.is_empty() {
            return Err(ConductionError::MaterialAssignment {
                what: "material table is empty".to_string(),
                fix: "supply at least one conductivity model".to_string(),
            });
        }
        Ok(Self { models })
    }

    /// The model for `id`.
    ///
    /// # Errors
    /// Unknown id.
    pub fn get(&self, id: MaterialId) -> Result<&ConductivityModel, ConductionError> {
        self.models
            .get(&id)
            .ok_or_else(|| ConductionError::MaterialAssignment {
                what: format!("unknown material id {}", id.0),
                fix: "assign only ids present in the material table".to_string(),
            })
    }

    /// How many models are stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// True when the table has no models. Constructor refuses this.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Union of retained `fs-matdb` receipts over every stored model.
    #[must_use]
    pub fn receipts(&self) -> Vec<&PropertyUsageReceipt> {
        self.models
            .values()
            .flat_map(ConductivityModel::receipts)
            .collect()
    }

    /// [`ProvenanceClass::MatdbReceipts`] only when every stored model
    /// is receipt-backed.
    #[must_use]
    pub fn provenance(&self) -> ProvenanceClass {
        if self
            .models
            .values()
            .all(|model| model.provenance() == ProvenanceClass::MatdbReceipts)
        {
            ProvenanceClass::MatdbReceipts
        } else {
            ProvenanceClass::Declared
        }
    }
}

/// One checked [`MaterialId`] per tetrahedron, plus the table they name.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementMaterials {
    table: MaterialTable,
    of_element: Vec<MaterialId>,
}

impl ElementMaterials {
    /// Bind a table to a per-element id vector.
    ///
    /// # Errors
    /// Empty assignment, unknown id, or an empty table (via [`MaterialTable::new`]).
    pub fn new(table: MaterialTable, of_element: Vec<MaterialId>) -> Result<Self, ConductionError> {
        if of_element.is_empty() {
            return Err(ConductionError::MaterialAssignment {
                what: "element material assignment is empty".to_string(),
                fix: "supply one MaterialId per tetrahedron".to_string(),
            });
        }
        for (e, &id) in of_element.iter().enumerate() {
            table.get(id).map_err(|err| match err {
                ConductionError::MaterialAssignment { what, fix } => {
                    ConductionError::MaterialAssignment {
                        what: format!("element {e}: {what}"),
                        fix,
                    }
                }
                other => other,
            })?;
        }
        Ok(Self { table, of_element })
    }

    /// Deterministic FNV-1a identity of the assignment: element count,
    /// then every element's stable [`MaterialId`] in order. Two
    /// assignments with the same identity name the same constitutive
    /// contract element-for-element; any reassignment or reordering
    /// moves it.
    #[must_use]
    pub fn identity(&self) -> u64 {
        fn mix(mut hash: u64, bytes: &[u8]) -> u64 {
            for byte in bytes {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
            hash
        }
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        hash = mix(
            hash,
            &u64::try_from(self.of_element.len())
                .unwrap_or(u64::MAX)
                .to_le_bytes(),
        );
        for id in &self.of_element {
            hash = mix(hash, &id.0.to_le_bytes());
        }
        hash
    }

    /// Map a labeled tet vector (region id per element) through a
    /// region→material table. This is the s93ej.1 → s93ej.2 handoff:
    /// mesh labels never become conductivity by themselves.
    ///
    /// # Errors
    /// Empty assignment, unmapped region, or an unknown material id.
    pub fn from_region_ids(
        table: MaterialTable,
        region_of_element: &[u32],
        region_to_material: &std::collections::BTreeMap<u32, MaterialId>,
    ) -> Result<Self, ConductionError> {
        if region_of_element.is_empty() {
            return Err(ConductionError::MaterialAssignment {
                what: "region-of-element vector is empty".to_string(),
                fix: "supply one region id per tetrahedron".to_string(),
            });
        }
        let mut of_element = Vec::with_capacity(region_of_element.len());
        for (e, &region) in region_of_element.iter().enumerate() {
            let id = *region_to_material.get(&region).ok_or_else(|| {
                ConductionError::MaterialAssignment {
                    what: format!("element {e} has unmapped region {region}"),
                    fix: "map every retained region id to a MaterialId".to_string(),
                }
            })?;
            of_element.push(id);
        }
        Self::new(table, of_element)
    }

    /// Lower an independently labeled tet volume into a conduction mesh
    /// and a checked constitutive assignment.
    ///
    /// Region labels never become conductivity by themselves: they only
    /// name rows in `region_to_material`. This crate does not depend on
    /// a particular mesher; the caller supplies the audited complex.
    ///
    /// # Errors
    /// [`ElementMaterials::from_region_ids`] refusals plus
    /// [`crate::mesh::ConductionMesh::new`] refusals and a length
    /// mismatch between tets and region ids.
    pub fn bind_labeled_volume(
        table: MaterialTable,
        complex: fs_rep_mesh::TetComplex,
        positions: Vec<[f64; 3]>,
        region_of_element: &[u32],
        region_to_material: &std::collections::BTreeMap<u32, MaterialId>,
    ) -> Result<(crate::mesh::ConductionMesh, Self), ConductionError> {
        if region_of_element.len() != complex.tets.len() {
            return Err(ConductionError::FieldLength {
                field: "region-of-element vector",
                expected: complex.tets.len(),
                found: region_of_element.len(),
            });
        }
        let assigned = Self::from_region_ids(table, region_of_element, region_to_material)?;
        let mesh = crate::mesh::ConductionMesh::new(complex, positions)?;
        assigned.validate_for(&mesh)?;
        Ok((mesh, assigned))
    }

    /// Require the assignment length to match the mesh.
    ///
    /// # Errors
    /// [`ConductionError::FieldLength`] on a length mismatch.
    pub fn validate_for(&self, mesh: &crate::mesh::ConductionMesh) -> Result<(), ConductionError> {
        if self.of_element.len() != mesh.element_count() {
            return Err(ConductionError::FieldLength {
                field: "element material assignment",
                expected: mesh.element_count(),
                found: self.of_element.len(),
            });
        }
        Ok(())
    }

    /// The constitutive model of tetrahedron `element`.
    ///
    /// # Errors
    /// Out-of-range element or unknown id (the latter is constructor-closed).
    pub fn model_for(&self, element: usize) -> Result<&ConductivityModel, ConductionError> {
        let id = *self
            .of_element
            .get(element)
            .ok_or(ConductionError::FieldLength {
                field: "element material assignment",
                expected: self.of_element.len(),
                found: element,
            })?;
        self.table.get(id)
    }

    /// Per-element ids, in mesh element order.
    #[must_use]
    pub fn of_element(&self) -> &[MaterialId] {
        &self.of_element
    }

    /// The admitted table.
    #[must_use]
    pub const fn table(&self) -> &MaterialTable {
        &self.table
    }

    /// Receipts of the models actually named by the assignment.
    ///
    /// Unused table entries do not travel with the solve.
    #[must_use]
    pub fn receipts(&self) -> Vec<&PropertyUsageReceipt> {
        let used: std::collections::BTreeSet<MaterialId> =
            self.of_element.iter().copied().collect();
        used.iter()
            .filter_map(|id| self.table.models.get(id))
            .flat_map(ConductivityModel::receipts)
            .collect()
    }

    /// True when any element-assigned conductivity model varies with temperature.
    #[must_use]
    pub fn is_temperature_dependent(&self) -> bool {
        let used: std::collections::BTreeSet<MaterialId> =
            self.of_element.iter().copied().collect();
        used.iter()
            .filter_map(|id| self.table.models.get(id))
            .any(ConductivityModel::is_temperature_dependent)
    }

    /// [`ProvenanceClass::MatdbReceipts`] only when every assigned model
    /// is receipt-backed.
    #[must_use]
    pub fn provenance(&self) -> ProvenanceClass {
        let used: std::collections::BTreeSet<MaterialId> =
            self.of_element.iter().copied().collect();
        if used.iter().all(|id| {
            self.table
                .models
                .get(id)
                .is_some_and(|model| model.provenance() == ProvenanceClass::MatdbReceipts)
        }) {
            ProvenanceClass::MatdbReceipts
        } else {
            ProvenanceClass::Declared
        }
    }
}

/// What a conductivity is, bound into the identity of a durable snapshot.
///
/// A table sampled from a card is bound by its property, the temperatures
/// it was sampled over and every sample's receipt, which names the selected
/// claim, the query and the card's sources; its sampled values follow from
/// those. A declared table has no card, so its knots are bound themselves.
/// Only a body on the composition contract has such an identity.
#[cfg(feature = "component")]
fn bind_receipts(hasher: &mut fs_blake3::DomainHasher, receipts: &[PropertyUsageReceipt]) {
    hasher.update(&(receipts.len() as u64).to_le_bytes());
    for receipt in receipts {
        hasher.update(receipt.content_hash().as_bytes());
    }
}

#[cfg(feature = "component")]
impl ConductivityTable {
    /// Bind this table to `hasher` (see [`bind_receipts`]).
    pub(crate) fn bind_identity(&self, hasher: &mut fs_blake3::DomainHasher) {
        hasher.update(&(self.knots.len() as u64).to_le_bytes());
        if self.receipts.is_empty() {
            hasher.update(&[0]);
            for &(kelvin, conductivity) in &self.knots {
                hasher.update(&kelvin.to_bits().to_le_bytes());
                hasher.update(&conductivity.to_bits().to_le_bytes());
            }
        } else {
            hasher.update(&[1]);
            hasher.update(&(self.property.len() as u64).to_le_bytes());
            hasher.update(self.property.as_bytes());
            for &(kelvin, _) in &self.knots {
                hasher.update(&kelvin.to_bits().to_le_bytes());
            }
            bind_receipts(hasher, &self.receipts);
        }
    }
}

#[cfg(feature = "component")]
impl ConductivityModel {
    /// Bind this model to `hasher`: its kind, a constant tensor's entries
    /// and receipts, a principal frame's axes, and each table
    /// ([`ConductivityTable::bind_identity`]).
    pub(crate) fn bind_identity(&self, hasher: &mut fs_blake3::DomainHasher) {
        let matrix = |hasher: &mut fs_blake3::DomainHasher, entries: &[[f64; 3]; 3]| {
            for value in entries.iter().flatten() {
                hasher.update(&value.to_bits().to_le_bytes());
            }
        };
        match &self.kind {
            ConductivityKind::ConstantTensor { tensor, receipts } => {
                hasher.update(&[0]);
                matrix(hasher, tensor);
                bind_receipts(hasher, receipts);
            }
            ConductivityKind::ScaledTensor { tensor, scale } => {
                hasher.update(&[3]);
                matrix(hasher, tensor);
                scale.bind_identity(hasher);
            }
            ConductivityKind::Isotropic(table) => {
                hasher.update(&[1]);
                table.bind_identity(hasher);
            }
            ConductivityKind::Orthotropic { axes, tables } => {
                hasher.update(&[2]);
                matrix(hasher, axes);
                for table in tables.as_ref() {
                    table.bind_identity(hasher);
                }
            }
        }
    }
}

#[cfg(feature = "component")]
impl ElementMaterials {
    /// Bind the assignment to `hasher`: every element's id in order, then
    /// every model of the table under its id.
    pub(crate) fn bind_identity(&self, hasher: &mut fs_blake3::DomainHasher) {
        hasher.update(&(self.of_element.len() as u64).to_le_bytes());
        for id in &self.of_element {
            hasher.update(&id.0.to_le_bytes());
        }
        hasher.update(&(self.table.models.len() as u64).to_le_bytes());
        for (id, model) in &self.table.models {
            hasher.update(&id.0.to_le_bytes());
            model.bind_identity(hasher);
        }
    }
}

#[cfg(test)]
mod global_constant_tests {
    use super::*;
    use fs_evidence::ValidityDomain;
    use fs_matdb::{InterpolationPolicy, PropertyClaim, Provenance, UncertaintyModel};

    fn source(
        value: PropertyValue,
        validity: ValidityDomain,
        interpolation: InterpolationPolicy,
    ) -> (ClaimSet, ClaimId) {
        let mut claims = ClaimSet::new();
        let id = claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new("thermal-conductivity", CONDUCTIVITY_DIMS),
                value,
                validity,
                interpolation,
                uncertainty: UncertaintyModel::Unstated,
                observations: Vec::new(),
                provenance: Provenance {
                    source: "declared numerical constant fixture".into(),
                    license: "internal-test-use".into(),
                    artifact: None,
                },
            })
            .unwrap();
        (claims, id)
    }

    #[test]
    fn g0_global_constant_keeps_pinned_receipt_and_does_not_change_sampled_span() {
        let (claims, id) = source(
            PropertyValue::Scalar {
                value: 10.0,
                dims: CONDUCTIVITY_DIMS,
            },
            ValidityDomain::unconstrained(),
            InterpolationPolicy::ConstantWithinValidity,
        );
        let sampled = ConductivityTable::from_claims_pinned(
            &claims,
            "thermal-conductivity",
            &[290.0, 310.0],
            id,
        )
        .unwrap();
        assert!(sampled.eval(320.0).is_err());
        let global = ConductivityTable::from_unbounded_constant_claim(
            &claims,
            "thermal-conductivity",
            300.0,
            id,
        )
        .unwrap();
        assert_eq!(global.span(), TemperatureSpan::Unbounded);
        assert_eq!(global.provenance(), ProvenanceClass::MatdbReceipts);
        assert_eq!(global.eval(320.0).unwrap(), 10.0);
        let point = QueryPoint::new().with("T", 300.0).unwrap();
        let original = claims
            .query_pinned("thermal-conductivity", &point, id)
            .unwrap();
        assert_eq!(global.receipts(), &[original.receipt]);
        assert!(sampled.eval(320.0).is_err());
        for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                ConductivityTable::from_unbounded_constant_claim(
                    &claims,
                    "thermal-conductivity",
                    temperature,
                    id
                )
                .is_err()
            );
        }
    }

    #[test]
    fn g0_global_constant_refuses_bounded_scalar_and_flat_curve() {
        for (value, validity, interpolation) in [
            (
                PropertyValue::Scalar {
                    value: 10.0,
                    dims: CONDUCTIVITY_DIMS,
                },
                ValidityDomain::unconstrained().with("T", 290.0, 310.0),
                InterpolationPolicy::ConstantWithinValidity,
            ),
            (
                PropertyValue::Scalar {
                    value: 10.0,
                    dims: CONDUCTIVITY_DIMS,
                },
                ValidityDomain::unconstrained().with("pressure", 0.0, 1.0),
                InterpolationPolicy::ConstantWithinValidity,
            ),
            (
                PropertyValue::Curve {
                    abscissa: "T".into(),
                    abscissa_dims: Dims([0, 0, 0, 1, 0, 0]),
                    knots: vec![(290.0, 10.0), (310.0, 10.0)],
                    dims: CONDUCTIVITY_DIMS,
                },
                ValidityDomain::unconstrained(),
                InterpolationPolicy::LinearInside,
            ),
        ] {
            let (claims, id) = source(value, validity, interpolation);
            assert!(
                ConductivityTable::from_unbounded_constant_claim(
                    &claims,
                    "thermal-conductivity",
                    300.0,
                    id
                )
                .is_err()
            );
        }
    }
}
