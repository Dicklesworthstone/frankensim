//! Thermal contact resistance on explicitly paired, coincident P1 faces.
//!
//! A contact interface is represented by duplicated vertices: each solid owns
//! its temperature trace, so the discrete field may jump.  For area-specific
//! resistance `R''` and conductance `g = 1/R''`, each paired face contributes
//!
//! ```text
//! integral_Gamma g (T_a - T_b) (v_a - v_b) dA
//! ```
//!
//! using the exact P1 triangle mass matrix.  Every geometrically coincident
//! boundary-face pair must be declared.  Missing bindings refuse instead of
//! silently becoming perfect contact or an adiabatic gap.

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::ContentHash;
use fs_exec::Cx;
use fs_matdb::{
    ClaimId, ClaimSelection, InterfaceSystemCard, MaterialCard, PropertyKey, PropertyLineSlice,
    PropertyUsageReceipt, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_sparse::Coo;

use crate::ConductionError;
use crate::bc::ThermalBoundary;
use crate::material::ConductivityModel;
use crate::mesh::ConductionMesh;

mod sensitivity;

pub use fs_material::thermal::interface::{
    AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS, AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
};

/// One evidence-bearing area-specific interface resistance.
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceResistance {
    value_m2_k_per_w: f64,
    uncertainty: UncertaintyModel,
    card_identity: ContentHash,
    receipt: PropertyUsageReceipt,
    value_origin: ResistanceValueOrigin,
}

/// Where an [`InterfaceResistance`]'s NUMBER came from.
///
/// The card identity and receipt record the material authority. They do not,
/// by themselves, say that the retained value is the card's own claim: a
/// measured as-built bond line yields `R'' = t / k` where `k` is the card's
/// and `t` is metrology's. Recording that split is the difference between
/// citing a card and laundering a measurement through one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResistanceValueOrigin {
    /// The value is the card's selected property claim.
    CardClaim,
    /// The value was supplied by the caller — typically derived from a
    /// measured as-built field — while the retained card supplies only the
    /// material authority behind it.
    CallerSupplied {
        /// Why this caller-supplied value is authoritative here.
        rationale: String,
    },
}

impl InterfaceResistance {
    /// Resolve one ordered interface card under an explicit query point and
    /// selection policy.  The query receipt and card identity travel with the
    /// resulting operator input.
    ///
    /// # Errors
    /// A typed interface refusal for a missing, ambiguous, out-of-domain, or
    /// non-positive claim; [`ConductionError::Dimensions`] for a claim that is
    /// not in m² K/W.
    pub fn from_card(
        interface_name: &str,
        card: &InterfaceSystemCard,
        point: &QueryPoint,
        policy: SelectionPolicy,
    ) -> Result<Self, ConductionError> {
        Self::from_card_selected(
            interface_name,
            card,
            point,
            InterfaceClaimSelection::Policy(policy),
        )
    }

    /// Resolve one exact claim pinned by the caller's project bytes.
    ///
    /// A pin disambiguates competing claims; it does not bypass property,
    /// dimensional, validity, finiteness, or positivity checks.
    ///
    /// # Errors
    /// The same refusals as [`Self::from_card`], plus the upstream pinned
    /// claim refusals.
    pub fn from_card_pinned(
        interface_name: &str,
        card: &InterfaceSystemCard,
        point: &QueryPoint,
        pinned: ClaimId,
    ) -> Result<Self, ConductionError> {
        Self::from_card_selected(
            interface_name,
            card,
            point,
            InterfaceClaimSelection::Pinned(pinned),
        )
    }

    /// Preserve the original typed query refusal for internal trial admission.
    /// The public diagnostic and successful source receipt remain unchanged.
    pub(crate) fn from_card_pinned_with_query_refusal(
        interface_name: &str,
        card: &InterfaceSystemCard,
        point: &QueryPoint,
        pinned: ClaimId,
        on_refusal: &mut dyn FnMut(&fs_matdb::MatDbError),
    ) -> Result<Self, ConductionError> {
        Self::from_card_selected_with_query_refusal(
            interface_name, card, point, InterfaceClaimSelection::Pinned(pinned), on_refusal,
        )
    }

    fn from_card_selected(
        interface_name: &str,
        card: &InterfaceSystemCard,
        point: &QueryPoint,
        selection: InterfaceClaimSelection,
    ) -> Result<Self, ConductionError> {
        Self::from_card_selected_with_query_refusal(
            interface_name, card, point, selection, &mut |_| {},
        )
    }

    fn from_card_selected_with_query_refusal(
        interface_name: &str,
        card: &InterfaceSystemCard,
        point: &QueryPoint,
        selection: InterfaceClaimSelection,
        on_refusal: &mut dyn FnMut(&fs_matdb::MatDbError),
    ) -> Result<Self, ConductionError> {
        if interface_name.trim().is_empty() {
            return Err(interface_error(
                "<unnamed>",
                "interface name is blank",
                "name the scenario interface so diagnostics and receipts can identify it",
            ));
        }
        let answer = match selection {
            InterfaceClaimSelection::Policy(policy) => card.claims().query(
                AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                point,
                policy,
            ),
            InterfaceClaimSelection::Pinned(pinned) => card.claims().query_pinned(
                AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY,
                point,
                pinned,
            ),
        }
            .map_err(|error| {
                on_refusal(&error);
                interface_error(
                    interface_name,
                    format!(
                        "fs-matdb refused {AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY:?}: {error}"
                    ),
                    "attach exactly one in-domain thermal-resistance claim to the ordered interface card",
                )
            })?;
        let sample = &answer.evidence.value;
        if sample.dims != AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS {
            return Err(ConductionError::Dimensions {
                context: format!(
                    "interface {interface_name:?} property {AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY:?}"
                ),
                expected: AREA_SPECIFIC_THERMAL_RESISTANCE_DIMS.0,
                found: sample.dims.0,
            });
        }
        if !(sample.value.is_finite() && sample.value > 0.0) {
            return Err(interface_error(
                interface_name,
                format!(
                    "area-specific resistance {} m^2 K/W must be finite and strictly positive",
                    sample.value
                ),
                "supply a positive measured or model-card resistance; perfect contact is not an implicit default",
            ));
        }
        Ok(Self {
            value_m2_k_per_w: sample.value,
            uncertainty: sample.uncertainty.clone(),
            card_identity: card.content_hash(),
            receipt: answer.receipt,
            value_origin: ResistanceValueOrigin::CardClaim,
        })
    }

    /// Derive a per-face resistance whose VALUE is caller-supplied while the
    /// material authority stays this card's.
    ///
    /// This is how a measured as-built field reaches the operator: a bond-line
    /// thickness map becomes `R''_i = t_i / k`, where `k` is the card's
    /// property and `t_i` is metrology's. The returned resistance retains this
    /// card's identity and receipt, and records
    /// [`ResistanceValueOrigin::CallerSupplied`] so a later reader can tell
    /// that the number is not the card's own claim.
    ///
    /// The supplied `uncertainty` must describe the SUPPLIED value, not the
    /// card's. It is the caller's obligation to compose the metrology and
    /// material contributions; this crate does not infer one from the other,
    /// and [`UncertaintyModel::Unstated`] remains an honest unknown.
    ///
    /// # Errors
    /// A non-finite or non-positive value, or a blank rationale.
    pub fn with_measured_value(
        &self,
        value_m2_k_per_w: f64,
        uncertainty: UncertaintyModel,
        rationale: impl Into<String>,
    ) -> Result<Self, ConductionError> {
        let rationale = rationale.into();
        if rationale.trim().is_empty() {
            return Err(interface_error(
                "<measured>",
                "measured interface resistance has a blank rationale",
                "state why this measured value is authoritative for this face",
            ));
        }
        if !value_m2_k_per_w.is_finite() || value_m2_k_per_w <= 0.0 {
            return Err(interface_error(
                "<measured>",
                "measured interface resistance is not finite and positive",
                "supply a positive measured resistance; perfect contact is not an implicit default",
            ));
        }
        Ok(Self {
            value_m2_k_per_w,
            uncertainty,
            card_identity: self.card_identity,
            receipt: self.receipt.clone(),
            value_origin: ResistanceValueOrigin::CallerSupplied { rationale },
        })
    }

    /// Whether this value is the card's own claim or a caller-supplied one.
    #[must_use]
    pub const fn value_origin(&self) -> &ResistanceValueOrigin {
        &self.value_origin
    }

    /// Area-specific resistance, m² K/W.
    #[must_use]
    pub const fn value_m2_k_per_w(&self) -> f64 {
        self.value_m2_k_per_w
    }

    /// Stated source uncertainty. [`UncertaintyModel::Unstated`] remains an
    /// explicit unknown, never a zero-width band.
    #[must_use]
    pub const fn uncertainty(&self) -> &UncertaintyModel {
        &self.uncertainty
    }

    /// Ordered interface-system-card identity.
    #[must_use]
    pub const fn card_identity(&self) -> ContentHash {
        self.card_identity
    }

    /// Receipt for the exact selected property claim.
    #[must_use]
    pub const fn receipt(&self) -> &PropertyUsageReceipt {
        &self.receipt
    }

    /// Convert the area-specific claim into one K/W series term.
    ///
    /// # Errors
    /// A typed interface refusal when `area_m2` is not finite and positive.
    pub fn term_for_area(
        &self,
        name: impl Into<String>,
        area_m2: f64,
    ) -> Result<ThermalResistanceTerm, ConductionError> {
        let name = name.into();
        if !(area_m2.is_finite() && area_m2 > 0.0) {
            return Err(interface_error(
                &name,
                format!("interface area {area_m2} m^2 must be finite and positive"),
                "supply the physical contact area used by both the operator and resistance budget",
            ));
        }
        let value = self.value_m2_k_per_w / area_m2;
        let uncertainty = match self.uncertainty {
            UncertaintyModel::Unstated => ResistanceUncertainty::Unstated,
            UncertaintyModel::HalfWidth {
                half_width,
                confidence,
            } => ResistanceUncertainty::HalfWidth {
                half_width: half_width / area_m2,
                confidence,
            },
            UncertaintyModel::RelativeHalfWidth {
                fraction,
                confidence,
            } => ResistanceUncertainty::HalfWidth {
                half_width: fraction * value.abs(),
                confidence,
            },
            // This budget combines terms at a confidence level. A range has
            // none, so its term stays unbounded here.
            UncertaintyModel::Range { .. } => ResistanceUncertainty::Unstated,
        };
        ThermalResistanceTerm::new(
            name,
            value,
            uncertainty,
            ResistanceOrigin::InterfaceCard {
                card_identity: self.card_identity,
                receipt: self.receipt.clone(),
            },
        )
    }
}

#[derive(Debug, Clone, Copy)]
enum InterfaceClaimSelection {
    Policy(SelectionPolicy),
    Pinned(ClaimId),
}

/// Uncertainty on one total-resistance term in K/W.
#[derive(Debug, Clone, PartialEq)]
pub enum ResistanceUncertainty {
    /// No quantitative uncertainty was supplied.  This is an unbounded term,
    /// not a zero-width interval.
    Unstated,
    /// Symmetric half-width at a stated confidence.
    HalfWidth {
        /// Half-width in K/W.
        half_width: f64,
        /// Confidence strictly inside `(0, 1)`.
        confidence: f64,
    },
}

impl ResistanceUncertainty {
    fn validate(&self, name: &str) -> Result<(), ConductionError> {
        match self {
            Self::Unstated => Ok(()),
            Self::HalfWidth {
                half_width,
                confidence,
            } if half_width.is_finite()
                && *half_width >= 0.0
                && confidence.is_finite()
                && *confidence > 0.0
                && *confidence < 1.0 =>
            {
                Ok(())
            }
            Self::HalfWidth {
                half_width,
                confidence,
            } => Err(interface_error(
                name,
                format!(
                    "resistance half-width {half_width} K/W and confidence {confidence} are inadmissible"
                ),
                "use a finite non-negative half-width and confidence strictly inside (0, 1)",
            )),
        }
    }
}

/// Where one K/W term came from.
#[derive(Debug, Clone, PartialEq)]
pub enum ResistanceOrigin {
    /// A caller declaration with a nonblank rationale.
    Declared {
        /// Why this term is authoritative for the current calculation.
        rationale: String,
    },
    /// An ordered interface card plus its selected-property receipt.
    InterfaceCard {
        /// Identity of the ordered surfaces, environment, and history.
        card_identity: ContentHash,
        /// Exact material-property selection receipt.
        receipt: PropertyUsageReceipt,
    },
    /// Bulk conductivity evaluated at one explicit reference state. Geometry
    /// is caller-supplied; this is not a temperature-dependent layer solve.
    BulkMaterialCard {
        /// Exact immutable bulk material card.
        card_identity: ContentHash,
        /// Conductivity selection and complete reference query point.
        receipt: PropertyUsageReceipt,
        /// Source conductivity uncertainty, before any reciprocal transform.
        conductivity_uncertainty: UncertaintyModel,
        /// Caller-supplied uniform slab thickness [m].
        length_m: f64,
        /// Caller-supplied heat-flow cross-section [m²].
        area_m2: f64,
    },
    /// Steady one-dimensional conduction over the retained face-temperature
    /// interval, integrating the original piecewise-affine conductivity law.
    BulkMaterialTemperatureSpan {
        /// Exact immutable bulk material card.
        card_identity: ContentHash,
        /// Every crossed source breakpoint, including its original answer,
        /// uncertainty and receipt. Endpoints are the admitted face temperatures.
        conductivity: PropertyLineSlice,
        /// Caller-supplied uniform slab thickness [m].
        length_m: f64,
        /// Caller-supplied heat-flow cross-section [m²].
        area_m2: f64,
    },
    /// A homogeneous tensor reduced under an explicit transport constraint at
    /// one reference temperature. The original model retains its declarations
    /// or material-property receipts; geometry and the constraint are inputs.
    BulkConductivityModel {
        /// Original conductivity model, including every source receipt.
        conductivity: Box<ConductivityModel>,
        /// Temperature at which the tensor was evaluated [K].
        reference_temperature_k: f64,
        /// Normalized world-space direction along the slab thickness.
        normal: [f64; 3],
        /// Which uniform vector field is constrained to the slab normal.
        constraint: SlabTransportConstraint,
        /// Caller-supplied uniform slab thickness [m].
        length_m: f64,
        /// Caller-supplied heat-flow cross-section [m²].
        area_m2: f64,
    },
}

/// Boundary assumption for reducing homogeneous anisotropic conduction to a
/// scalar bulk resistance. These assumptions agree for an isotropic material
/// or a principal direction, but generally differ for a rotated tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabTransportConstraint {
    /// Uniform temperature gradient along the normal: `R=L/(A nᵀ K n)`.
    /// The resulting heat flux may have tangential components, which the
    /// surrounding boundary conditions must permit.
    NormalTemperatureGradient,
    /// Uniform heat flux along the normal: `R=(L/A) nᵀ K⁻¹ n`.
    /// The resulting temperature gradient may have tangential components.
    /// This is compatible with adiabatic lateral faces and appropriately
    /// varying end temperatures, not generally with isothermal end faces.
    NormalHeatFlux,
}

/// Exact conductivity source and complete, fixed-context face temperatures.
#[derive(Debug, Clone, Copy)]
pub struct SlabConductivityQuery<'a> {
    /// Static conductivity along the one-dimensional heat-flow direction.
    pub property: &'a PropertyKey,
    /// Absolute-temperature coordinate in kelvin, using the source's own name.
    pub temperature_axis: &'a str,
    /// Colder face; every non-temperature source condition must be supplied.
    pub lower: &'a QueryPoint,
    /// Hotter face; only the temperature coordinate may change.
    pub upper: &'a QueryPoint,
    /// One source selection must support the entire temperature interval.
    pub selection: SelectionPolicy,
}

/// One named K/W term in a series thermal-resistance network.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalResistanceTerm {
    name: String,
    value_k_per_w: f64,
    uncertainty: ResistanceUncertainty,
    origin: ResistanceOrigin,
}

impl ThermalResistanceTerm {
    /// Reduce a homogeneous conductivity tensor at one reference temperature
    /// into a series resistance with an explicit transport constraint.
    ///
    /// The nonzero world-space normal is normalized and retained. A scaled
    /// Cholesky solve evaluates the resistivity quadratic form without forming
    /// an inverse. The model, its original receipts, geometry, temperature and
    /// constraint remain available in [`ResistanceOrigin::BulkConductivityModel`].
    /// No uncertainty transform is inferred.
    ///
    /// This is the exact uniform-field bulk reduction for the chosen
    /// constraint. It does not model anisotropic end effects, spreading,
    /// lateral leakage or contact resistance. In particular, a rotated slab
    /// with both isothermal end faces and adiabatic sides generally requires
    /// the spatial conduction solver. A temperature-dependent model is frozen
    /// at the retained reference temperature, as with [`Self::slab_from_card`].
    ///
    /// # Errors
    /// Refuses invalid geometry, temperature, or normal; propagates source
    /// temperature-domain refusals; refuses a tensor or resistance that cannot
    /// retain a finite positive numerical representation.
    pub fn slab_from_model(
        name: impl Into<String>,
        length_m: f64,
        area_m2: f64,
        normal: [f64; 3],
        reference_temperature_k: f64,
        conductivity: &ConductivityModel,
        constraint: SlabTransportConstraint,
    ) -> Result<Self, ConductionError> {
        let name = name.into();
        for (label, value) in [
            ("length", length_m),
            ("area", area_m2),
            ("reference temperature", reference_temperature_k),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(interface_error(
                    &name,
                    format!("slab {label} {value} must be finite and positive"),
                    "supply positive SI geometry and absolute temperature",
                ));
            }
        }
        let normal_scale = normal.iter().fold(0.0f64, |s, v| s.max(v.abs()));
        if !normal.iter().all(|v| v.is_finite()) || normal_scale == 0.0 {
            return Err(interface_error(
                &name,
                "slab normal must be a finite nonzero direction",
                "supply the world-space direction along the slab thickness",
            ));
        }
        let scaled = normal.map(|v| v / normal_scale);
        let norm = scaled[0].hypot(scaled[1]).hypot(scaled[2]);
        let normal = scaled.map(|v| v / norm);
        let tensor = conductivity.tensor_at(reference_temperature_k)?;
        let resistivity = directional_resistivity(tensor, normal, constraint).ok_or_else(|| {
            interface_error(
                &name,
                "tensor reduction did not retain finite positive conductivity/resistivity",
                "use a numerically resolvable positive-definite conductivity tensor",
            )
        })?;
        Self::new(
            name,
            (length_m / area_m2) * resistivity,
            ResistanceUncertainty::Unstated,
            ResistanceOrigin::BulkConductivityModel {
                conductivity: Box::new(conductivity.clone()),
                reference_temperature_k,
                normal,
                constraint,
                length_m,
                area_m2,
            },
        )
    }

    /// Integrate sourced k(T) for a uniform, steady one-dimensional slab with
    /// fixed face temperatures and no internal generation or lateral losses.
    /// Fourier's law gives `Q = A/L * integral(T_cold..T_hot) k(T) dT`, hence
    /// `R = L/(A * mean_T(k))`. All crossed source knots are retained; a single
    /// midpoint conductivity is not substituted. The integral is exact for the
    /// admitted piecewise-affine source law up to floating-point rounding.
    ///
    /// The selected scalar is the conductivity component along heat flow, not
    /// a declaration of isotropy. A temperature-labelled effective coefficient
    /// is interpreted as a local law by this explicit engineering reduction.
    /// Source/interpolation uncertainty and geometry uncertainty are not
    /// propagated: resistance uncertainty stays unstated, while every original
    /// conductivity uncertainty remains in the retained source answers.
    ///
    /// This term applies to its retained face temperatures. Changing a face
    /// temperature requires resolving the term again. It can enter an existing
    /// series budget only after the caller has established consistent interface
    /// temperatures; summing such terms does not solve nonlinear interfaces.
    ///
    /// # Errors
    /// Refuses non-positive geometry, wrong quantity kinds, non-increasing
    /// absolute temperatures, unknown temperature support, changed conditions,
    /// source holes/switching, discrete-only spans and non-positive conductivity.
    pub fn slab_over_temperature_span_from_card(
        name: impl Into<String>,
        length_m: f64,
        area_m2: f64,
        card: &MaterialCard,
        query: SlabConductivityQuery<'_>,
    ) -> Result<Self, ConductionError> {
        use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
        use fs_qty::{QuantitySpec, Temperature};

        let name = name.into();
        let invalid = |reason: &str| {
            interface_error(
                &name,
                reason,
                "supply positive SI geometry and one continuously supported conductivity source at fixed conditions",
            )
        };
        if !length_m.is_finite() || length_m <= 0.0 || !area_m2.is_finite() || area_m2 <= 0.0 {
            return Err(invalid("slab length and area must be finite and positive"));
        }
        let semantic = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
        if query.property.quantity() != semantic(QuantityKind::ThermalConductivity)
            && query.property.quantity() != QuantitySpec::dimensional(crate::CONDUCTIVITY_DIMS)
        {
            return Err(invalid("slab property must be static thermal conductivity"));
        }
        let mut endpoints = [0.0; 2];
        for (index, point) in [query.lower, query.upper].iter().enumerate() {
            let Some(&temperature) = point.axes().get(query.temperature_axis) else {
                return Err(invalid(
                    "both slab faces need the declared temperature axis",
                ));
            };
            if !temperature.is_finite()
                || temperature <= 0.0
                || point
                    .axis_quantities()
                    .get(query.temperature_axis)
                    .is_some_and(|q| {
                        *q != semantic(QuantityKind::AbsoluteTemperature)
                            && *q != QuantitySpec::dimensional(Temperature::DIMS)
                    })
            {
                return Err(invalid(
                    "slab face temperatures must be positive absolute kelvin",
                ));
            }
            endpoints[index] = temperature;
        }
        if endpoints[0] >= endpoints[1] {
            return Err(invalid("slab source temperatures must strictly increase"));
        }
        let conductivity = card
            .claims()
            .query_line_typed(
                query.property,
                query.temperature_axis,
                query.lower,
                query.upper,
                ClaimSelection::Policy(query.selection),
            )
            .map_err(|error| invalid(&format!("continuous slab conductivity refused: {error}")))?;
        let selected = conductivity.knots[0].1.receipt.selected;
        let claim = card
            .claims()
            .claim(selected)
            .expect("canonical source line selected an immutable claim");
        let mut has_temperature_axis = false;
        for (axis, dims) in claim.value.axes() {
            if axis == query.temperature_axis {
                if dims != Temperature::DIMS {
                    return Err(invalid(
                        "source temperature axis has incompatible dimensions",
                    ));
                }
                has_temperature_axis = true;
            }
        }
        if !has_temperature_axis && !claim.validity.bounds().contains_key(query.temperature_axis) {
            return Err(invalid(
                "source does not declare temperature support for this slab",
            ));
        }
        for (_, answer) in &conductivity.knots {
            let k = answer.evidence.value.value;
            if !k.is_finite() || k <= 0.0 {
                return Err(invalid(
                    "conductivity must be finite and positive over the whole slab",
                ));
            }
        }
        let width = endpoints[1] - endpoints[0];
        // Normalize widths before summing, avoiding an unnecessary large
        // integral when its temperature average is still representable.
        let mean = conductivity.knots.windows(2).fold(0.0, |sum, pair| {
            let average =
                0.5 * pair[0].1.evidence.value.value + 0.5 * pair[1].1.evidence.value.value;
            sum + average * ((pair[1].0 - pair[0].0) / width)
        });
        if !mean.is_finite() || mean <= 0.0 {
            return Err(invalid(
                "mean slab conductivity is not positive and representable",
            ));
        }
        Self::new(
            name,
            length_m / mean / area_m2,
            ResistanceUncertainty::Unstated,
            ResistanceOrigin::BulkMaterialTemperatureSpan {
                card_identity: card.content_hash(),
                conductivity,
                length_m,
                area_m2,
            },
        )
    }

    /// Steady heat rate [W] from the retained hotter face to the colder face.
    /// Uses only the source interval admitted by
    /// [`Self::slab_over_temperature_span_from_card`], so new face temperatures
    /// cannot silently reuse an old temperature-dependent resistance.
    pub fn source_span_heat_rate_w(&self) -> Result<f64, ConductionError> {
        let ResistanceOrigin::BulkMaterialTemperatureSpan { conductivity, .. } = &self.origin
        else {
            return Err(interface_error(
                &self.name,
                "this resistance has no admitted pair of face temperatures",
                "resolve a slab over an explicit supported temperature span",
            ));
        };
        let lower = conductivity.knots[0].0;
        let upper = conductivity.knots[conductivity.knots.len() - 1].0;
        let heat = (upper - lower) / self.value_k_per_w;
        if !heat.is_finite() || heat <= 0.0 {
            return Err(interface_error(
                &self.name,
                "slab heat rate is not positive and representable",
                "rescale the supplied geometry or temperature span",
            ));
        }
        Ok(heat)
    }

    /// Resolve scalar conductivity at `point` and form the reference-state
    /// slab resistance `L/(k A)` [K/W]. The exact source receipt and caller
    /// geometry are retained. Only that reference state is admitted: this
    /// does not extend a point measurement over a finite temperature range,
    /// integrate a nonlinear layer, or infer heat capacity or contact losses.
    ///
    /// The resulting resistance uncertainty is explicitly unstated. The
    /// original conductivity uncertainty remains in the origin; no geometry
    /// uncertainty or reciprocal uncertainty propagation is claimed.
    ///
    /// # Errors
    /// Refuses invalid geometry, non-conductivity keys, unsupported or
    /// ambiguous source queries, and non-positive/non-finite results.
    pub fn slab_from_card(
        name: impl Into<String>,
        length_m: f64,
        area_m2: f64,
        card: &MaterialCard,
        property: &PropertyKey,
        point: &QueryPoint,
        policy: SelectionPolicy,
    ) -> Result<Self, ConductionError> {
        use fs_qty::QuantitySpec;
        use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};

        let name = name.into();
        for (label, value) in [("length", length_m), ("area", area_m2)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(interface_error(
                    &name,
                    format!("slab {label} {value} must be finite and positive"),
                    "supply positive SI geometry",
                ));
            }
        }
        let conductivity = QuantitySpec::semantic(SemanticType::new(
            QuantityKind::ThermalConductivity,
            ValueForm::Static,
        ));
        if property.quantity() != conductivity
            && property.quantity() != QuantitySpec::dimensional(crate::CONDUCTIVITY_DIMS)
        {
            return Err(interface_error(
                &name,
                "slab property is not static scalar thermal conductivity",
                "select a thermal-conductivity key in W/(m K)",
            ));
        }
        let answer = card
            .claims()
            .query_typed(property, point, policy)
            .map_err(|error| {
                interface_error(
                    &name,
                    format!("fs-matdb refused slab conductivity: {error}"),
                    "select one supported conductivity claim at the complete reference state",
                )
            })?;
        let sample = &answer.evidence.value;
        if !(sample.value.is_finite() && sample.value > 0.0) {
            return Err(interface_error(
                &name,
                "slab conductivity must be finite and positive",
                "supply a positive source conductivity",
            ));
        }
        Self::new(
            name,
            length_m / sample.value / area_m2,
            ResistanceUncertainty::Unstated,
            ResistanceOrigin::BulkMaterialCard {
                card_identity: card.content_hash(),
                conductivity_uncertainty: sample.uncertainty.clone(),
                receipt: answer.receipt,
                length_m,
                area_m2,
            },
        )
    }

    /// Build a caller-declared term.  The declaration is allowed for analytic
    /// fixtures and explicit engineering inputs, but it never masquerades as
    /// material-card provenance.
    pub fn declared(
        name: impl Into<String>,
        value_k_per_w: f64,
        uncertainty: ResistanceUncertainty,
        rationale: impl Into<String>,
    ) -> Result<Self, ConductionError> {
        let rationale = rationale.into();
        if rationale.trim().is_empty() {
            return Err(interface_error(
                "<declared-term>",
                "declared resistance rationale is blank",
                "record why the declared value applies",
            ));
        }
        Self::new(
            name,
            value_k_per_w,
            uncertainty,
            ResistanceOrigin::Declared { rationale },
        )
    }

    /// Create the exact geometric contribution `L/(k A)` as a declared term.
    pub fn slab(
        name: impl Into<String>,
        length_m: f64,
        conductivity_w_per_mk: f64,
        area_m2: f64,
        uncertainty: ResistanceUncertainty,
        rationale: impl Into<String>,
    ) -> Result<Self, ConductionError> {
        let name = name.into();
        for (label, value) in [
            ("length", length_m),
            ("conductivity", conductivity_w_per_mk),
            ("area", area_m2),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(interface_error(
                    &name,
                    format!("slab {label} {value} must be finite and positive"),
                    "supply positive SI geometry and conductivity values",
                ));
            }
        }
        Self::declared(
            name,
            length_m / (conductivity_w_per_mk * area_m2),
            uncertainty,
            rationale,
        )
    }

    fn new(
        name: impl Into<String>,
        value_k_per_w: f64,
        uncertainty: ResistanceUncertainty,
        origin: ResistanceOrigin,
    ) -> Result<Self, ConductionError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(interface_error(
                "<unnamed>",
                "series-resistance term name is blank",
                "name every layer and interface so the budget is actionable",
            ));
        }
        if !(value_k_per_w.is_finite() && value_k_per_w > 0.0) {
            return Err(interface_error(
                &name,
                format!("thermal resistance {value_k_per_w} K/W must be finite and positive"),
                "supply a positive resistance; zero contact resistance is never inferred",
            ));
        }
        uncertainty.validate(&name)?;
        Ok(Self {
            name,
            value_k_per_w,
            uncertainty,
            origin,
        })
    }

    /// Stable term name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Resistance in K/W.
    #[must_use]
    pub const fn value_k_per_w(&self) -> f64 {
        self.value_k_per_w
    }

    /// Quantitative or explicitly unstated uncertainty.
    #[must_use]
    pub const fn uncertainty(&self) -> &ResistanceUncertainty {
        &self.uncertainty
    }

    /// Provenance class and retained receipt, when present.
    #[must_use]
    pub const fn origin(&self) -> &ResistanceOrigin {
        &self.origin
    }
}

// K = D L Lᵀ D, where D contains sqrt(K_ii). Equilibration avoids powers of
// the conductivity scale in the determinant and the inverse. The existing
// model admits roundoff-sized asymmetry, so factor its symmetric part.
fn directional_resistivity(
    tensor: [[f64; 3]; 3],
    normal: [f64; 3],
    constraint: SlabTransportConstraint,
) -> Option<f64> {
    let diagonal = std::array::from_fn::<_, 3, _>(|i| tensor[i][i].sqrt());
    if !diagonal.iter().all(|d| d.is_finite() && *d > 0.0) {
        return None;
    }
    let symmetric_entry = |i: usize, j: usize| {
        0.5 * (tensor[i][j] / diagonal[i] / diagonal[j]
            + tensor[j][i] / diagonal[j] / diagonal[i])
    };
    let l10 = symmetric_entry(1, 0);
    let l20 = symmetric_entry(2, 0);
    let l11 = (-l10).mul_add(l10, 1.0).sqrt();
    let l21 = (-l20).mul_add(l10, symmetric_entry(2, 1)) / l11;
    let l22 = (-l20).mul_add(l20, (-l21).mul_add(l21, 1.0)).sqrt();
    if ![l11, l22].iter().all(|v| v.is_finite() && *v > 0.0) || !l21.is_finite() {
        return None;
    }
    let resistivity = match constraint {
        SlabTransportConstraint::NormalTemperatureGradient => {
            let p = std::array::from_fn::<_, 3, _>(|i| diagonal[i] * normal[i]);
            let z0 = l10.mul_add(p[1], l20.mul_add(p[2], p[0]));
            let z1 = l11.mul_add(p[1], l21 * p[2]);
            let z2 = l22 * p[2];
            let norm = z0.hypot(z1).hypot(z2);
            (1.0 / norm) / norm
        }
        SlabTransportConstraint::NormalHeatFlux => {
            let y0 = normal[0] / diagonal[0];
            let y1 = (-l10).mul_add(y0, normal[1] / diagonal[1]) / l11;
            let y2 = (-l20).mul_add(y0, (-l21).mul_add(y1, normal[2] / diagonal[2]))
                / l22;
            y0.mul_add(y0, y1.mul_add(y1, y2 * y2))
        }
    };
    (resistivity.is_finite() && resistivity > 0.0).then_some(resistivity)
}

/// Conservative uncertainty summary for a series sum.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesResistanceBudget {
    /// Sum of all term values, K/W.
    pub value_k_per_w: f64,
    /// Sum of every stated symmetric half-width, K/W.
    pub stated_half_width_k_per_w: f64,
    /// Lowest confidence among stated bands, or `None` when none are stated.
    pub confidence_floor: Option<f64>,
    /// Terms whose uncertainty is unbounded/unstated.
    pub unbounded_terms: Vec<String>,
}

impl SeriesResistanceBudget {
    /// Complete conservative half-width, or `None` while any term is
    /// unbounded.  Unknown uncertainty never collapses to zero.
    #[must_use]
    pub fn complete_half_width_k_per_w(&self) -> Option<f64> {
        self.unbounded_terms
            .is_empty()
            .then_some(self.stated_half_width_k_per_w)
    }
}

/// Deterministic series network.  Terms are sorted by name before summation,
/// so input permutation cannot move a floating-point bit.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesThermalResistance {
    terms: Vec<ThermalResistanceTerm>,
    budget: SeriesResistanceBudget,
}

impl SeriesThermalResistance {
    /// Build a nonempty, uniquely named series network.
    pub fn new(mut terms: Vec<ThermalResistanceTerm>) -> Result<Self, ConductionError> {
        if terms.is_empty() {
            return Err(interface_error(
                "<series-network>",
                "thermal-resistance network has no terms",
                "declare every solid layer and interface in the heat path",
            ));
        }
        terms.sort_by(|a, b| a.name.cmp(&b.name));
        for pair in terms.windows(2) {
            if pair[0].name == pair[1].name {
                return Err(interface_error(
                    &pair[0].name,
                    "series-resistance term name is duplicated",
                    "give each physical layer/interface a unique stable name",
                ));
            }
        }
        let mut value = 0.0f64;
        let mut stated_half_width = 0.0f64;
        let mut confidence_floor: Option<f64> = None;
        let mut unbounded_terms = Vec::new();
        for term in &terms {
            value += term.value_k_per_w;
            if !value.is_finite() {
                return Err(interface_error(
                    &term.name,
                    "series resistance overflowed the finite range",
                    "rescale or correct the resistance inputs",
                ));
            }
            match term.uncertainty {
                ResistanceUncertainty::Unstated => unbounded_terms.push(term.name.clone()),
                ResistanceUncertainty::HalfWidth {
                    half_width,
                    confidence,
                } => {
                    stated_half_width += half_width;
                    if !stated_half_width.is_finite() {
                        return Err(interface_error(
                            &term.name,
                            "series uncertainty half-width overflowed the finite range",
                            "rescale or correct the resistance uncertainty inputs",
                        ));
                    }
                    confidence_floor = Some(
                        confidence_floor.map_or(confidence, |current| current.min(confidence)),
                    );
                }
            }
        }
        Ok(Self {
            terms,
            budget: SeriesResistanceBudget {
                value_k_per_w: value,
                stated_half_width_k_per_w: stated_half_width,
                confidence_floor,
                unbounded_terms,
            },
        })
    }

    /// Canonically sorted terms.
    #[must_use]
    pub fn terms(&self) -> &[ThermalResistanceTerm] {
        &self.terms
    }

    /// Conservative sum and uncertainty completeness.
    #[must_use]
    pub const fn budget(&self) -> &SeriesResistanceBudget {
        &self.budget
    }
}

/// One oriented pair of coincident boundary-face slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct InterfaceFacePair {
    /// Side A boundary-face slot.
    pub side_a: usize,
    /// Side B boundary-face slot.
    pub side_b: usize,
}

impl InterfaceFacePair {
    fn normalized(self) -> (usize, usize) {
        if self.side_a < self.side_b {
            (self.side_a, self.side_b)
        } else {
            (self.side_b, self.side_a)
        }
    }
}

/// One named interface surface, possibly tessellated into many face pairs.
///
/// `resistances` holds exactly one entry when the surface is uniform and one
/// entry per face pair when it is mapped; `mapped` distinguishes the two so a
/// single-face mapped surface stays distinguishable from a uniform one. Both
/// invariants are established at construction and never re-derived.
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceSurface {
    name: String,
    face_pairs: Vec<InterfaceFacePair>,
    resistances: Vec<InterfaceResistance>,
    mapped: bool,
}

/// One interface surface expanded into per-face units, ready to bind.
struct ExpandedSurface {
    name: String,
    mapped: bool,
    card_identity: ContentHash,
    receipt: PropertyUsageReceipt,
    faces: Vec<(InterfaceFacePair, InterfaceResistance)>,
}

impl InterfaceSurface {
    /// Bind a named ordered card result to explicit oriented face pairs, with
    /// ONE area-specific resistance across the whole surface.
    pub fn new(
        name: impl Into<String>,
        face_pairs: Vec<InterfaceFacePair>,
        resistance: InterfaceResistance,
    ) -> Result<Self, ConductionError> {
        let name = admit_surface_name(name)?;
        admit_face_pairs(&name, &face_pairs)?;
        Ok(Self {
            name,
            face_pairs,
            resistances: vec![resistance],
            mapped: false,
        })
    }

    /// Bind a SPATIALLY VARYING area-specific resistance: one value per face
    /// pair, index-paired to `face_pairs`.
    ///
    /// This is the seam a measured as-built field drives — a bond-line
    /// thickness map becomes `R'' = t / k` per face, a roughness map becomes a
    /// per-face contact conductance. Converting a measured field into these
    /// values is the CALLER's job; this crate takes no dependency on the
    /// metrology layer and asserts nothing about where the numbers came from.
    ///
    /// # The map varies the VALUE, not the AUTHORITY
    ///
    /// Every supplied resistance must cite the SAME material card. A thickness
    /// map over one bond line is one material measured in many places, so a
    /// surface whose faces disagree about their card is not a map — it is two
    /// interfaces wearing one name, and it refuses. Declare them as separate
    /// named surfaces instead.
    ///
    /// # Errors
    /// A blank name, no face pairs, a resistance count that does not match the
    /// face-pair count, or resistances citing more than one card identity.
    pub fn new_mapped(
        name: impl Into<String>,
        face_pairs: Vec<InterfaceFacePair>,
        resistances: Vec<InterfaceResistance>,
    ) -> Result<Self, ConductionError> {
        let name = admit_surface_name(name)?;
        admit_face_pairs(&name, &face_pairs)?;
        if resistances.len() != face_pairs.len() {
            return Err(interface_error(
                &name,
                format!(
                    "mapped interface has {} resistances for {} face pairs",
                    resistances.len(),
                    face_pairs.len()
                ),
                "supply exactly one area-specific resistance per declared face pair, in the same order",
            ));
        }
        let first = resistances[0].card_identity;
        if let Some(position) = resistances
            .iter()
            .position(|entry| entry.card_identity != first)
        {
            return Err(interface_error(
                &name,
                format!("mapped interface face {position} cites a different material card"),
                "a resistance map varies the value, not the authority; declare separately named surfaces for distinct cards",
            ));
        }
        Ok(Self {
            name,
            face_pairs,
            resistances,
            mapped: true,
        })
    }

    /// Expand into per-face `(pair, resistance)` units in the crate's
    /// deterministic face order.
    ///
    /// Binding each resistance to its own pair BEFORE the sort is the whole
    /// safety property: the reorder moves them together because they are one
    /// value. Sorting the pairs and indexing a parallel resistance array
    /// afterwards would hand every face a neighbour's resistance and report
    /// nothing wrong anywhere.
    fn expand(self) -> ExpandedSurface {
        let card_identity = self.resistances[0].card_identity;
        let receipt = self.resistances[0].receipt.clone();
        let mut faces: Vec<(InterfaceFacePair, InterfaceResistance)> = if self.mapped {
            self.face_pairs.into_iter().zip(self.resistances).collect()
        } else {
            let uniform = &self.resistances[0];
            self.face_pairs
                .into_iter()
                .map(|pair| (pair, uniform.clone()))
                .collect()
        };
        faces.sort_by_key(|(pair, _)| pair.normalized());
        ExpandedSurface {
            name: self.name,
            mapped: self.mapped,
            card_identity,
            receipt,
            faces,
        }
    }

    /// Stable interface name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Ordered face pairs.
    #[must_use]
    pub fn face_pairs(&self) -> &[InterfaceFacePair] {
        &self.face_pairs
    }

    /// Evidence-bearing resistance for a UNIFORM surface.
    ///
    /// Returns `None` for a mapped surface: there is no single value, and
    /// returning the first face's would be a quietly wrong answer to
    /// "what is this interface's resistance?".
    #[must_use]
    pub fn resistance(&self) -> Option<&InterfaceResistance> {
        if self.mapped {
            None
        } else {
            self.resistances.first()
        }
    }

    /// Per-face-pair resistances in declared order, for a MAPPED surface.
    #[must_use]
    pub fn face_resistances(&self) -> Option<&[InterfaceResistance]> {
        if self.mapped {
            Some(&self.resistances)
        } else {
            None
        }
    }

    /// Whether this surface carries a spatially varying resistance.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        self.mapped
    }
}

fn admit_surface_name(name: impl Into<String>) -> Result<String, ConductionError> {
    let name = name.into();
    if name.trim().is_empty() {
        return Err(interface_error(
            "<unnamed>",
            "interface surface name is blank",
            "use the scenario interface name",
        ));
    }
    Ok(name)
}

/// Refuse two bound surfaces sharing one name, on a NAME-SORTED slice.
///
/// Each named scenario interface must be bound exactly once; two cards under
/// one name is an ambiguity the operator cannot resolve.
fn refuse_duplicate_names(surfaces: &[InterfaceSurface]) -> Result<(), ConductionError> {
    for names in surfaces.windows(2) {
        if names[0].name == names[1].name {
            return Err(interface_error(
                &names[0].name,
                "interface surface name is duplicated",
                "bind each named scenario interface exactly once",
            ));
        }
    }
    Ok(())
}

fn admit_face_pairs(name: &str, face_pairs: &[InterfaceFacePair]) -> Result<(), ConductionError> {
    if face_pairs.is_empty() {
        return Err(interface_error(
            name,
            "interface surface has no paired faces",
            "bind at least one coincident face pair",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
struct BoundFacePair {
    pair: InterfaceFacePair,
    /// Side-A vertices and corresponding side-B vertices in the same order.
    side_a_vertices: [usize; 3],
    side_b_vertices: [usize; 3],
    area_m2: f64,
    /// The resistance governing THIS face.
    ///
    /// Held per face rather than per surface so that the deterministic
    /// face-pair sort in [`ThermalInterfaces::new`] cannot separate a face
    /// from its value: they move as one unit because they ARE one unit. A
    /// parallel array indexed alongside the sorted pairs would silently give
    /// every face a neighbour's resistance, with no error anywhere.
    resistance: InterfaceResistance,
}

#[derive(Debug, Clone, PartialEq)]
struct BoundSurface {
    name: String,
    faces: Vec<BoundFacePair>,
    /// Shared material-card identity and its usage receipt. Uniform and
    /// mapped surfaces alike cite exactly one card, so this stays
    /// surface-level; only the VALUE varies per face.
    card_identity: ContentHash,
    receipt: PropertyUsageReceipt,
    mapped: bool,
}

/// Complete, fail-closed contact-interface set for one mesh/boundary pair.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalInterfaces {
    surfaces: Vec<BoundSurface>,
}

impl ThermalInterfaces {
    // Retain the checked geometry while refreshing only already-owned local
    // sources. The ordered faces and original card identity cannot change.
    pub(super) fn update_surfaces(&mut self, surfaces: &[InterfaceSurface]) -> Result<(), ConductionError> {
        for source in surfaces {
            let source = source.clone().expand();
            let bound = self.surfaces.iter_mut().find(|surface| surface.name == source.name)
                .ok_or_else(|| super::invalid("contact coefficient refresh lost its bound surface"))?;
            if bound.card_identity != source.card_identity || bound.faces.len() != source.faces.len()
                || bound.faces.iter().zip(&source.faces).any(|(face, (pair, _))| face.pair != *pair) {
                return Err(super::invalid("contact coefficient refresh changed its ordered geometry or source identity"));
            }
            for (face, (_, resistance)) in bound.faces.iter_mut().zip(source.faces) {
                face.resistance = resistance;
            }
            bound.receipt = source.receipt;
            bound.mapped = source.mapped;
        }
        Ok(())
    }

    // Geometry admission keeps every exact declaration. A separate integration
    // view excludes patches whose common-refinement owner integrates them all.
    pub(super) fn excluding(&self, names: &BTreeSet<String>) -> Self {
        Self { surfaces: self.surfaces.iter().filter(|surface| !names.contains(&surface.name))
            .cloned().collect() }
    }

    /// Validate and bind every coincident boundary-face pair.
    ///
    /// Geometry matching is intentionally exact in coordinate-bit space.  It
    /// supports matching P1 traces only; nonmatching/mortar contact requires a
    /// separately verified projection and is refused here.
    pub fn new(
        mesh: &ConductionMesh,
        boundary: &ThermalBoundary,
        mut surfaces: Vec<InterfaceSurface>,
    ) -> Result<Self, ConductionError> {
        let candidates = coincident_candidates(mesh)?;
        let candidate_keys = candidates
            .iter()
            .map(|pair| pair.normalized())
            .collect::<BTreeSet<_>>();
        surfaces.sort_by(|a, b| a.name.cmp(&b.name));
        refuse_duplicate_names(&surfaces)?;

        let mut claimed = BTreeSet::new();
        let mut bound_surfaces = Vec::with_capacity(surfaces.len());
        for surface in surfaces {
            let surface = surface.expand();
            let mut bound_faces = Vec::with_capacity(surface.faces.len());
            for (pair, face_resistance) in surface.faces {
                if pair.side_a >= mesh.boundary().len() || pair.side_b >= mesh.boundary().len() {
                    return Err(interface_error(
                        &surface.name,
                        format!(
                            "face pair ({}, {}) is outside the {}-face boundary",
                            pair.side_a,
                            pair.side_b,
                            mesh.boundary().len()
                        ),
                        "use boundary-face slots from this ConductionMesh",
                    ));
                }
                if pair.side_a == pair.side_b {
                    return Err(interface_error(
                        &surface.name,
                        format!("face slot {} is paired with itself", pair.side_a),
                        "pair one face from each duplicated solid trace",
                    ));
                }
                let key = pair.normalized();
                if !candidate_keys.contains(&key) {
                    return Err(interface_error(
                        &surface.name,
                        format!(
                            "face pair ({}, {}) is not exactly coincident matching P1 geometry",
                            pair.side_a, pair.side_b
                        ),
                        "use exact duplicated interface coordinates or a future nonmatching mortar path",
                    ));
                }
                if !claimed.insert(key) {
                    return Err(interface_error(
                        &surface.name,
                        format!("face pair ({}, {}) was bound more than once", key.0, key.1),
                        "assign every coincident pair to exactly one interface card",
                    ));
                }
                for slot in [pair.side_a, pair.side_b] {
                    if boundary.condition_for(slot).is_some() {
                        return Err(interface_error(
                            &surface.name,
                            format!(
                                "interface face slot {slot} also carries an external boundary condition"
                            ),
                            "leave paired faces in the explicit adiabatic remainder; the interface operator owns their transfer",
                        ));
                    }
                }
                let b_for_a = matching_vertices(mesh, pair)?;
                let side_a_vertices = mesh.boundary()[pair.side_a]
                    .vertices
                    .map(|vertex| vertex as usize);
                let side_b_vertices =
                    b_for_a.map(|local| mesh.boundary()[pair.side_b].vertices[local] as usize);
                bound_faces.push(BoundFacePair {
                    pair,
                    side_a_vertices,
                    side_b_vertices,
                    area_m2: mesh.boundary()[pair.side_a].area,
                    resistance: face_resistance,
                });
            }
            bound_surfaces.push(BoundSurface {
                name: surface.name,
                faces: bound_faces,
                card_identity: surface.card_identity,
                receipt: surface.receipt,
                mapped: surface.mapped,
            });
        }

        if let Some(&(a, b)) = candidate_keys.difference(&claimed).next() {
            return Err(interface_error(
                "<undeclared>",
                format!("coincident boundary faces {a} and {b} have no interface card"),
                "declare the named interface and bind an in-domain fs-matdb resistance; zero resistance is never assumed",
            ));
        }
        Ok(Self {
            surfaces: bound_surfaces,
        })
    }

    /// Coincident matching-face candidates in deterministic boundary-slot
    /// order.  Slot order is diagnostic only; callers must assign semantic A/B
    /// orientation when constructing [`InterfaceFacePair`].
    pub fn coincident_face_pairs(
        mesh: &ConductionMesh,
    ) -> Result<Vec<InterfaceFacePair>, ConductionError> {
        coincident_candidates(mesh).map(<[_]>::to_vec)
    }

    pub(crate) fn require_no_undeclared(mesh: &ConductionMesh) -> Result<(), ConductionError> {
        if let Some(pair) = coincident_candidates(mesh)?.first() {
            return Err(interface_error(
                "<undeclared>",
                format!(
                    "coincident boundary faces {} and {} require an interface card",
                    pair.side_a, pair.side_b
                ),
                "construct ThermalInterfaces and pass it to assembly/solve; zero resistance is never assumed",
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_for(
        &self,
        mesh: &ConductionMesh,
        boundary: &ThermalBoundary,
    ) -> Result<(), ConductionError> {
        let candidates = coincident_candidates(mesh)?
            .iter()
            .copied()
            .map(InterfaceFacePair::normalized)
            .collect::<BTreeSet<_>>();
        let bound = self
            .surfaces
            .iter()
            .flat_map(|surface| surface.faces.iter())
            .map(|face| face.pair.normalized())
            .collect::<BTreeSet<_>>();
        if candidates != bound {
            return Err(interface_error(
                "<binding>",
                "contact-interface face set does not match the supplied mesh",
                "rebuild ThermalInterfaces from the exact mesh and boundary used by this solve",
            ));
        }
        for surface in &self.surfaces {
            for face in &surface.faces {
                for slot in [face.pair.side_a, face.pair.side_b] {
                    if boundary.condition_for(slot).is_some() {
                        return Err(interface_error(
                            &surface.name,
                            format!(
                                "interface face slot {slot} now carries an external boundary condition"
                            ),
                            "rebuild the boundary with paired faces in its explicit adiabatic remainder",
                        ));
                    }
                }
                let side_a_vertices = mesh.boundary()[face.pair.side_a]
                    .vertices
                    .map(|vertex| vertex as usize);
                let mapping = matching_vertices(mesh, face.pair)?;
                let side_b_vertices =
                    mapping.map(|local| mesh.boundary()[face.pair.side_b].vertices[local] as usize);
                if side_a_vertices != face.side_a_vertices
                    || side_b_vertices != face.side_b_vertices
                    || mesh.boundary()[face.pair.side_a].area.to_bits() != face.area_m2.to_bits()
                {
                    return Err(interface_error(
                        &surface.name,
                        format!(
                            "contact-interface face pair ({}, {}) changed after binding",
                            face.pair.side_a, face.pair.side_b
                        ),
                        "rebuild ThermalInterfaces after changing mesh geometry or topology",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Bound interface-surface count (one receipt per surface).
    #[must_use]
    pub fn surface_count(&self) -> usize {
        self.surfaces.len()
    }

    /// Whether the named bound surface carries a spatially varying resistance.
    ///
    /// `None` when no surface has that name. A report layer needs this to say
    /// whether an interface's resistance was one declared card value or a
    /// per-face map, which is a materially different provenance claim even
    /// though both cite one card.
    #[must_use]
    pub fn surface_is_mapped(&self, name: &str) -> Option<bool> {
        self.surfaces
            .iter()
            .find(|surface| surface.name == name)
            .map(|surface| surface.mapped)
    }

    /// Per-face area-specific resistances of the named bound surface, in the
    /// crate's deterministic bound-face order.
    ///
    /// Exposed so a caller can verify that a supplied map survived binding
    /// intact rather than trusting that it did.
    #[must_use]
    pub fn surface_face_resistances(&self, name: &str) -> Option<Vec<f64>> {
        self.surfaces
            .iter()
            .find(|surface| surface.name == name)
            .map(|surface| {
                surface
                    .faces
                    .iter()
                    .map(|face| face.resistance.value_m2_k_per_w)
                    .collect()
            })
    }

    /// Aggregate one flux record per named interface.
    pub fn fluxes(&self, temperature: &[f64]) -> Result<Vec<InterfaceFlux>, ConductionError> {
        let maximum_vertex = self
            .surfaces
            .iter()
            .flat_map(|surface| surface.faces.iter())
            .flat_map(|face| face.side_a_vertices.into_iter().chain(face.side_b_vertices))
            .max()
            .unwrap_or(0);
        if temperature.len() <= maximum_vertex {
            return Err(ConductionError::FieldLength {
                field: "temperature for interface flux",
                expected: maximum_vertex + 1,
                found: temperature.len(),
            });
        }
        let mut out = Vec::with_capacity(self.surfaces.len());
        for surface in &self.surfaces {
            let mut area_m2 = 0.0f64;
            let mut heat_rate = 0.0f64;
            let mut conductance = 0.0f64;
            for face in &surface.faces {
                let conductance_density = 1.0 / face.resistance.value_m2_k_per_w;
                let mean_jump = face
                    .side_a_vertices
                    .iter()
                    .zip(face.side_b_vertices)
                    .map(|(&a, b)| temperature[a] - temperature[b])
                    .sum::<f64>()
                    / 3.0;
                let face_conductance = face.area_m2 * conductance_density;
                area_m2 += face.area_m2;
                conductance += face_conductance;
                heat_rate = face_conductance.mul_add(mean_jump, heat_rate);
            }
            out.push(InterfaceFlux {
                interface: surface.name.clone(),
                area_m2,
                conductance_w_per_k: conductance,
                mean_jump_k: heat_rate / conductance,
                heat_rate_a_to_b_w: heat_rate,
                card_identity: surface.card_identity,
                receipt: surface.receipt.clone(),
            });
        }
        Ok(out)
    }

    pub(crate) fn assemble_into(&self, cx: &Cx<'_>, coo: &mut Coo) -> Result<(), ConductionError> {
        let mut face_index = 0usize;
        for surface in &self.surfaces {
            for face in &surface.faces {
                let conductance_density = 1.0 / face.resistance.value_m2_k_per_w;
                if face_index.is_multiple_of(crate::assemble::ASSEMBLY_TILE) {
                    cx.checkpoint().map_err(|_| ConductionError::Cancelled {
                        stage: "assemble-interfaces",
                        at: face_index,
                    })?;
                }
                for a in 0..3 {
                    let va = face.side_a_vertices[a];
                    let wa = face.side_b_vertices[a];
                    for b in 0..3 {
                        let vb = face.side_a_vertices[b];
                        let wb = face.side_b_vertices[b];
                        let value = face_conductance(conductance_density, face.area_m2, a, b);
                        coo.push(va, vb, value);
                        coo.push(wa, wb, value);
                        coo.push(va, wb, -value);
                        coo.push(wa, vb, -value);
                    }
                }
                face_index += 1;
            }
        }
        Ok(())
    }
}

/// One entry of a contact face's conductance block, W/K: the consistent P1
/// face mass `A (1 + δ_ab) / 12` between the face's local vertices `a` and
/// `b`, times the conductance density `1 / R''`.
///
/// [`ThermalInterfaces::assemble_into`] takes its entries from here.
fn face_conductance(conductance_density: f64, area_m2: f64, a: usize, b: usize) -> f64 {
    let mass = if a == b {
        area_m2 / 6.0
    } else {
        area_m2 / 12.0
    };
    conductance_density * mass
}

/// Integrated heat transfer across one named interface.
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceFlux {
    /// Stable scenario/interface name.
    pub interface: String,
    /// Total paired area, m².
    pub area_m2: f64,
    /// `area/R''`, W/K.
    pub conductance_w_per_k: f64,
    /// Conductance-weighted `T_a - T_b`, K.
    pub mean_jump_k: f64,
    /// Positive from declared side A to side B, W.
    pub heat_rate_a_to_b_w: f64,
    /// Ordered interface-card identity.
    pub card_identity: ContentHash,
    /// Property selection receipt.
    pub receipt: PropertyUsageReceipt,
}

type PointKey = [u64; 3];
type FaceKey = [PointKey; 3];

fn point_key(point: [f64; 3]) -> PointKey {
    [point[0].to_bits(), point[1].to_bits(), point[2].to_bits()]
}

fn face_key(mesh: &ConductionMesh, slot: usize) -> FaceKey {
    let mut key = mesh.boundary()[slot]
        .vertices
        .map(|vertex| point_key(mesh.positions()[vertex as usize]));
    key.sort_unstable();
    key
}

/// The mesh's coincident boundary-face pairs, scanned once and kept on the
/// mesh (assembly checks them on every call; the mesh never changes). A
/// refusal is returned again by every call and nothing is kept.
fn coincident_candidates(mesh: &ConductionMesh) -> Result<&[InterfaceFacePair], ConductionError> {
    let kept = mesh.coincident_faces();
    if let Some(pairs) = kept.get() {
        return Ok(pairs);
    }
    let pairs = scan_coincident_candidates(mesh)?;
    Ok(kept.get_or_init(|| pairs))
}

fn scan_coincident_candidates(
    mesh: &ConductionMesh,
) -> Result<Vec<InterfaceFacePair>, ConductionError> {
    let mut groups = BTreeMap::<FaceKey, Vec<usize>>::new();
    for slot in 0..mesh.boundary().len() {
        groups.entry(face_key(mesh, slot)).or_default().push(slot);
    }
    let mut pairs = Vec::new();
    for slots in groups.values() {
        match slots.as_slice() {
            [_] => {}
            [a, b] => {
                let normal_a = mesh.boundary()[*a].outward_normal;
                let normal_b = mesh.boundary()[*b].outward_normal;
                let dot = normal_a[0].mul_add(
                    normal_b[0],
                    normal_a[1].mul_add(normal_b[1], normal_a[2] * normal_b[2]),
                );
                if dot > -1.0 + 64.0 * f64::EPSILON {
                    return Err(interface_error(
                        "<geometry>",
                        format!(
                            "coincident faces {a} and {b} do not have opposing normals (dot={dot})"
                        ),
                        "repair the duplicated solid orientation before applying contact transfer",
                    ));
                }
                pairs.push(InterfaceFacePair {
                    side_a: *a,
                    side_b: *b,
                });
            }
            many => {
                return Err(interface_error(
                    "<geometry>",
                    format!(
                        "{} boundary faces share one exact geometric triangle: {many:?}",
                        many.len()
                    ),
                    "supply a two-sided manifold interface or a separately modeled junction",
                ));
            }
        }
    }
    pairs.sort_by_key(|pair| pair.normalized());
    Ok(pairs)
}

pub(super) fn matching_vertices(
    mesh: &ConductionMesh,
    pair: InterfaceFacePair,
) -> Result<[usize; 3], ConductionError> {
    let a = &mesh.boundary()[pair.side_a];
    let b = &mesh.boundary()[pair.side_b];
    let mut mapping = [usize::MAX; 3];
    for (a_local, &a_vertex) in a.vertices.iter().enumerate() {
        let key = point_key(mesh.positions()[a_vertex as usize]);
        let matches = b
            .vertices
            .iter()
            .enumerate()
            .filter(|(_, vertex)| point_key(mesh.positions()[**vertex as usize]) == key)
            .map(|(local, _)| local)
            .collect::<Vec<_>>();
        if matches.len() != 1 {
            return Err(interface_error(
                "<geometry>",
                format!(
                    "face pair ({}, {}) does not have a unique exact vertex correspondence",
                    pair.side_a, pair.side_b
                ),
                "use matching P1 traces or a future nonmatching mortar path",
            ));
        }
        mapping[a_local] = matches[0];
    }
    Ok(mapping)
}

fn interface_error(
    interface: impl Into<String>,
    what: impl Into<String>,
    fix: impl Into<String>,
) -> ConductionError {
    ConductionError::Interface {
        interface: interface.into(),
        what: what.into(),
        fix: fix.into(),
    }
}
