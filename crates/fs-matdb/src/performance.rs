//! Dimensionless equipment performance curves on named SI coordinates.
//!
//! Polynomial coefficients use the EnergyPlus ordering. An axis evaluates as
//! `(x - origin) / scale`, so a Celsius-based source can declare an origin of
//! 273.15 K and a scale of 1 K while callers supply coherent SI temperatures.
//! Part-load and flow-fraction curves use dimensionless axes. Normalization at
//! a rating point is explicit and leaves the source coefficients intact.
//!
//! [`CurveCard::model`] is an ordinary `constitutive-v1` model. Existing
//! [`crate::NormalizedModelPack`] transport retains the complete source and
//! provenance. [`CurveCard::from_model`] admits the law-specific schema after
//! that transport. Extrapolation is visible in [`CurveValue::flag`], and
//! [`CurveCard::eval_in_domain`] refuses it for a scored calculation.

use std::collections::{BTreeMap, BTreeSet};

use fs_evidence::ValidityDomain;
use fs_qty::Dims;

use crate::{
    ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, MatDbError, Provenance,
};

/// Stable constitutive-v1 law identity for these dimensionless curves.
pub const PERFORMANCE_CURVE_LAW: &str = "equipment-performance-curve";

/// Polynomial order follows the corresponding EnergyPlus curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveForm {
    /// `c0 + c1*x + c2*x*x`.
    Quadratic,
    /// `c0 + c1*x + c2*x*x + c3*x*x*x`.
    Cubic,
    /// `c0 + c1*x + c2*x*x + c3*y + c4*y*y + c5*x*y`.
    Biquadratic,
    /// `c0 + c1*x + c2*y + c3*x*y`.
    Bilinear,
}

impl CurveForm {
    fn code(self) -> f64 {
        match self {
            Self::Quadratic => 0.0,
            Self::Cubic => 1.0,
            Self::Biquadratic => 2.0,
            Self::Bilinear => 3.0,
        }
    }

    fn sizes(self) -> (usize, usize) {
        match self {
            Self::Quadratic => (1, 3),
            Self::Cubic => (1, 4),
            Self::Biquadratic => (2, 6),
            Self::Bilinear => (2, 4),
        }
    }
}

/// Whether the authored polynomial is divided by its value at the rating point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveNormalization {
    /// Preserve the source's absolute dimensionless values.
    AsAuthored,
    /// Return a unit-valued correction at the supplied rating point.
    AtRating,
}

/// One named coordinate, expressed in coherent SI units before normalization.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveAxis {
    /// Exact name used in the card's validity domain.
    pub name: String,
    /// Dimensions of the SI coordinate, its origin, scale and rating point.
    pub dims: Dims,
    /// Source coordinate's zero in coherent SI.
    pub origin: f64,
    /// Positive coherent-SI increment corresponding to one source unit.
    pub scale: f64,
}

/// Domain status in declared axis order. The first exceeded axis is reported.
#[derive(Clone, Debug, PartialEq)]
pub enum CurveFlag {
    /// All supplied coordinates lie in the closed validity box.
    InBox,
    /// Evaluation used the continuation outside the declared validity box.
    Extrapolated {
        /// The first exceeded axis in the card's declared coordinate order.
        axis: String,
        /// Positive distance to the nearest validity boundary in that axis's SI units.
        distance: f64,
    },
}

/// Curve value and analytic derivatives with respect to the caller's SI inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveValue {
    /// Dimensionless equipment correction or source curve value.
    pub value: f64,
    /// One derivative per declared axis, in inverse coherent-SI axis units.
    pub gradient: Vec<f64>,
    /// Explicit validity status. Scored paths should use `eval_in_domain`.
    pub flag: CurveFlag,
}

/// Admitted immutable numerical snapshot of a constitutive performance law.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveCard {
    model: ConstitutiveModelCard,
    form: CurveForm,
    coefficients: Vec<f64>,
    axes: Vec<CurveAxis>,
    rating_point: Vec<f64>,
    divisor: f64,
}

fn invalid(reason: &'static str) -> MatDbError {
    MatDbError::UnsupportedEvaluation { reason }
}

impl CurveCard {
    /// Build a dimensionless polynomial with explicit coordinate units and rating.
    ///
    /// Every axis needs exactly one finite validity interval. Rating coordinates
    /// must lie in those intervals. `AtRating` requires a positive finite source
    /// value there. Part-load and flow-fraction curves use `Dims::NONE` axes.
    pub fn new(
        form: CurveForm,
        coefficients: Vec<f64>,
        axes: Vec<CurveAxis>,
        validity: ValidityDomain,
        rating_point: Vec<f64>,
        normalization: CurveNormalization,
        provenance: Provenance,
    ) -> Result<Self, MatDbError> {
        if axes.len() != rating_point.len() {
            return Err(invalid(
                "each performance axis requires a rating coordinate",
            ));
        }
        let mut parameters = BTreeMap::new();
        let mut insert = |name: String, value, dims| {
            parameters.insert(name, LawParameter { value, dims });
        };
        insert("form".into(), form.code(), Dims::NONE);
        insert(
            "normalize".into(),
            if normalization == CurveNormalization::AtRating {
                1.0
            } else {
                0.0
            },
            Dims::NONE,
        );
        for (i, (axis, &rating)) in axes.iter().zip(&rating_point).enumerate() {
            insert(format!("rating.{i}.{}", axis.name), rating, axis.dims);
            insert(format!("origin.{i}"), axis.origin, axis.dims);
            insert(format!("scale.{i}"), axis.scale, axis.dims);
        }
        for (i, &coefficient) in coefficients.iter().enumerate() {
            insert(format!("coefficient.{i}"), coefficient, Dims::NONE);
        }
        let model = ConstitutiveModelCard {
            law: LawId(PERFORMANCE_CURVE_LAW.into()),
            law_version: 1,
            parameters,
            state_schema_version: 0,
            initial_state: InitialStatePolicy::ZeroInternalState,
            validity,
            sources: provenance.artifact.into_iter().collect(),
            provenance,
        };
        Self::from_model(&model)
    }

    /// Admit a transported constitutive-v1 card without changing its coefficients.
    ///
    /// Law version 1 uses dimensionless `form` (0 quadratic, 1 cubic,
    /// 2 biquadratic, 3 bilinear), `normalize` (0 or 1), and contiguous
    /// `coefficient.N` parameters. Axis N has `rating.N.NAME`, `origin.N` and
    /// `scale.N`, all dimensioned alike. Its validity interval is keyed by NAME.
    /// Extra parameters, axes, unknown versions and stateful cards refuse.
    pub fn from_model(model: &ConstitutiveModelCard) -> Result<Self, MatDbError> {
        model.validate()?;
        if model.law.0 != PERFORMANCE_CURVE_LAW
            || model.law_version != 1
            || model.state_schema_version != 0
            || model.initial_state != InitialStatePolicy::ZeroInternalState
        {
            return Err(invalid(
                "unsupported performance law, version or state convention",
            ));
        }
        let parameter = |key: &str, dims| -> Result<f64, MatDbError> {
            let value = model
                .parameters
                .get(key)
                .ok_or_else(|| invalid("missing performance parameter"))?;
            if value.dims != dims {
                return Err(MatDbError::DimsMismatch {
                    key: Box::new(crate::PropertyKey::new(key, dims)),
                    expected: dims,
                    found: value.dims,
                });
            }
            Ok(value.value)
        };
        let form = match parameter("form", Dims::NONE)? {
            0.0 => CurveForm::Quadratic,
            1.0 => CurveForm::Cubic,
            2.0 => CurveForm::Biquadratic,
            3.0 => CurveForm::Bilinear,
            _ => return Err(invalid("unknown performance polynomial form")),
        };
        let normalized = match parameter("normalize", Dims::NONE)? {
            0.0 => false,
            1.0 => true,
            _ => return Err(invalid("performance normalization must be 0 or 1")),
        };
        let (axis_count, coefficient_count) = form.sizes();
        if model.parameters.len() != 2 + 3 * axis_count + coefficient_count
            || model.validity.bounds().len() != axis_count
            || model.validity.has_typed_axes()
        {
            return Err(invalid(
                "performance parameters or validity axes do not match the form",
            ));
        }
        let mut names = BTreeSet::new();
        let mut axes = Vec::with_capacity(axis_count);
        let mut rating_point = Vec::with_capacity(axis_count);
        for i in 0..axis_count {
            let prefix = format!("rating.{i}.");
            let mut matching = model
                .parameters
                .iter()
                .filter(|(key, _)| key.starts_with(&prefix));
            let (key, rating) = matching
                .next()
                .ok_or_else(|| invalid("missing performance rating axis"))?;
            if matching.next().is_some() {
                return Err(invalid("ambiguous performance rating axis"));
            }
            let name = &key[prefix.len()..];
            if name.is_empty()
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                || !names.insert(name)
            {
                return Err(invalid(
                    "performance axis names must be distinct constitutive identifiers",
                ));
            }
            let (lo, hi) = model
                .validity
                .bound(name)
                .ok_or_else(|| invalid("missing performance validity interval"))?;
            if !lo.is_finite()
                || !hi.is_finite()
                || lo > hi
                || rating.value < lo
                || rating.value > hi
            {
                return Err(invalid(
                    "rating point must lie inside a finite performance validity box",
                ));
            }
            let origin = parameter(&format!("origin.{i}"), rating.dims)?;
            let scale = parameter(&format!("scale.{i}"), rating.dims)?;
            if scale <= 0.0 {
                return Err(invalid("performance coordinate scale must be positive"));
            }
            axes.push(CurveAxis {
                name: name.into(),
                dims: rating.dims,
                origin,
                scale,
            });
            rating_point.push(rating.value);
        }
        let coefficients = (0..coefficient_count)
            .map(|i| parameter(&format!("coefficient.{i}"), Dims::NONE))
            .collect::<Result<Vec<_>, _>>()?;
        let mut card = Self {
            model: model.clone(),
            form,
            coefficients,
            axes,
            rating_point,
            divisor: 1.0,
        };
        if normalized {
            let rating = card.eval_in_domain(&card.rating_point)?.value;
            if rating <= 0.0 {
                return Err(invalid(
                    "normalization requires a positive performance value at rating",
                ));
            }
            card.divisor = rating;
        }
        Ok(card)
    }

    /// Original, complete constitutive model for existing pack transport.
    #[must_use]
    pub fn model(&self) -> &ConstitutiveModelCard {
        &self.model
    }

    /// Coordinates in source order with their units and affine transforms.
    #[must_use]
    pub fn axes(&self) -> &[CurveAxis] {
        &self.axes
    }

    /// Rating coordinates in coherent SI, in the same order as `axes`.
    #[must_use]
    pub fn rating_point(&self) -> &[f64] {
        &self.rating_point
    }

    fn classify(&self, x: &[f64]) -> Result<CurveFlag, MatDbError> {
        if x.len() != self.axes.len() {
            return Err(invalid("wrong number of performance coordinates"));
        }
        let mut flag = CurveFlag::InBox;
        for (axis, &coordinate) in self.axes.iter().zip(x) {
            if !coordinate.is_finite() {
                return Err(MatDbError::NonFiniteQueryPoint {
                    axis: axis.name.clone(),
                    bits: coordinate.to_bits(),
                });
            }
            let (lo, hi) = self.model.validity.bounds()[&axis.name];
            if matches!(flag, CurveFlag::InBox) && (coordinate < lo || coordinate > hi) {
                flag = CurveFlag::Extrapolated {
                    axis: axis.name.clone(),
                    distance: (coordinate - coordinate.clamp(lo, hi)).abs(),
                };
            }
        }
        Ok(flag)
    }

    /// Evaluate the polynomial continuation and report its validity explicitly.
    pub fn eval(&self, x: &[f64]) -> Result<CurveValue, MatDbError> {
        let flag = self.classify(x)?;
        self.evaluate(x, flag)
    }

    /// Evaluate only when every coordinate is supported, suitable for scored use.
    pub fn eval_in_domain(&self, x: &[f64]) -> Result<CurveValue, MatDbError> {
        let flag = self.classify(x)?;
        if matches!(flag, CurveFlag::Extrapolated { .. }) {
            return Err(invalid(
                "scored performance evaluation refuses extrapolation",
            ));
        }
        self.evaluate(x, flag)
    }

    fn evaluate(&self, coordinates: &[f64], flag: CurveFlag) -> Result<CurveValue, MatDbError> {
        let mut x = [0.0; 2];
        for (i, (axis, &value)) in self.axes.iter().zip(coordinates).enumerate() {
            x[i] = (value - axis.origin) / axis.scale;
            if !x[i].is_finite() {
                return Err(invalid("performance coordinate transform is not finite"));
            }
        }
        let (x, y) = (x[0], x[1]);
        let c = &self.coefficients;
        let (value, gradient) = match self.form {
            CurveForm::Quadratic => (c[0] + x * (c[1] + x * c[2]), vec![c[1] + 2.0 * c[2] * x]),
            CurveForm::Cubic => (
                c[0] + x * (c[1] + x * (c[2] + x * c[3])),
                vec![c[1] + x * (2.0 * c[2] + 3.0 * c[3] * x)],
            ),
            CurveForm::Biquadratic => (
                c[0] + x * (c[1] + x * c[2]) + y * (c[3] + y * c[4]) + c[5] * x * y,
                vec![
                    c[1] + 2.0 * c[2] * x + c[5] * y,
                    c[3] + 2.0 * c[4] * y + c[5] * x,
                ],
            ),
            CurveForm::Bilinear => (
                c[0] + c[1] * x + c[2] * y + c[3] * x * y,
                vec![c[1] + c[3] * y, c[2] + c[3] * x],
            ),
        };
        let value = value / self.divisor;
        let gradient: Vec<_> = gradient
            .iter()
            .zip(&self.axes)
            .map(|(d, a)| (d / self.divisor) / a.scale)
            .collect();
        if !value.is_finite() || gradient.iter().any(|d| !d.is_finite()) {
            return Err(invalid("performance value or derivative is not finite"));
        }
        Ok(CurveValue {
            value,
            gradient,
            flag,
        })
    }
}
