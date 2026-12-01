//! Source-retaining power-law leakage in the native passive pressure graph.
//!
//! The numerical law is shared with compartment mass transport through
//! `crate::leakage::PowerLaw`; no alternate crack or blower-door model lives here.

use crate::{LossElement, LossResistance, SourceProvenance, ToleranceBasis};
use crate::leakage::PowerLaw;
use super::GraphError;

/// An authored leakage coefficient and its original physical authority.
///
/// `law` declares volume flow at the donor. A `LossGraph` uses one conserved
/// density; variable-density rooms must use the compartment-network consumer.
#[derive(Clone, Debug, PartialEq)]
pub struct PowerLawLossElement {
    /// Nonblank branch identity.
    pub name: String,
    /// Validated coefficient, exponent and numerical regularization interval.
    pub law: PowerLaw,
    /// Caller-declared relative allowance on C in [0,1), retained, not propagated.
    pub uncertainty_rel: f64,
    /// Measured, published or analytic authority for the leakage declaration.
    pub source: SourceProvenance,
    /// Authority behind the declared allowance.
    pub tolerance_basis: ToleranceBasis,
}

impl PowerLawLossElement {
    /// Admit an explicitly sourced `Q=C sign(dp)|dp|^n` branch.
    ///
    /// C has units m³/(s Pa^n); `dp_reg_pa` is in Pa. The shared law uses
    /// a C1 cubic only inside that caller-declared regularization interval.
    /// The uncertainty is not inferred from a regression's standard errors.
    pub fn new(
        name: impl Into<String>,
        c: f64,
        n: f64,
        dp_reg_pa: f64,
        uncertainty_rel: f64,
        source: SourceProvenance,
        tolerance_basis: ToleranceBasis,
    ) -> Result<Self, GraphError> {
        let value = Self {
            name: name.into(),
            law: PowerLaw::new(c, n, dp_reg_pa).map_err(GraphError::PowerLaw)?,
            uncertainty_rel,
            source,
            tolerance_basis,
        };
        value.validate().map_err(GraphError::InvalidInput)?;
        Ok(value)
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self.name.trim().is_empty() {
            return Err("power-law branch name must be nonblank");
        }
        if !self.uncertainty_rel.is_finite() || !(0.0..1.0).contains(&self.uncertainty_rel) {
            return Err("power-law coefficient uncertainty must be in [0,1)");
        }
        if self.source.citation.trim().is_empty() || self.source.identifier.trim().is_empty() {
            return Err("power-law coefficient requires explicit source identity");
        }
        Ok(())
    }

    pub(super) fn zero_quadratic_metadata(&self) -> LossElement {
        LossElement {
            name: self.name.clone(),
            resistance: LossResistance::new(0.0),
            uncertainty_rel: self.uncertainty_rel,
            source: self.source.clone(),
            tolerance_basis: self.tolerance_basis,
            regime_validity: None,
        }
    }
}

