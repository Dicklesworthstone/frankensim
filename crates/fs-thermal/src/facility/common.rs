//! Shared error type and domain/port validation helpers for the KM6.1b
//! commercial kitchen elements.

use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::Cancelled;
use fs_ports::StableId;
use fs_ports::component::{ContractViolation, PortRole, PortSpec};

/// Structured error returned by KM6.1b kitchen dynamic, safety, and utility elements.
#[derive(Debug, Clone, PartialEq)]
pub enum KitchenElementError {
    /// A parameter or input is non-finite or outside its valid physical domain.
    Parameter {
        /// Parameter or input name with SI unit.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// An electrical phase count was not `1` or `3`.
    InvalidPhases {
        /// Rejected phase count.
        phases: u8,
    },
    /// A stream basis or port specification violated `fs-ports` invariants.
    StreamBasis(ContractViolation),
    /// Incompatible enthalpy reference datums when bridging or embedding streams.
    DatumMismatch {
        /// Expected or source enthalpy reference identifier.
        expected: String,
        /// Observed or mismatched enthalpy reference identifier.
        actual: String,
    },
    /// Reverse flow attempted to push a species absent from the subset basis
    /// through [`super::StreamBasisEmbedder`], which would violate species
    /// conservation.
    ReverseFlowAbsentSpecies {
        /// Superset carried coordinate index carrying nonzero fraction.
        superset_slot: usize,
        /// Observed mass fraction on the superset side.
        fraction: f64,
    },
    /// Input or output slice length did not match the component's port layout.
    VectorLength {
        /// Vector role (`"inputs"`, `"outputs"`, `"d_inputs"`, etc.).
        vector: &'static str,
        /// Expected scalar width.
        expected: usize,
        /// Observed scalar width.
        actual: usize,
    },
    /// A cookware or heated-equipment surface exceeded the temperature its
    /// material allows (e.g., PTFE's limit for continuous use, 260 C / 533.15 K,
    /// or the melting point of the tin in tin-lined copper, 231.93 C / 505.08 K).
    SurfaceCeilingExceeded {
        /// Surface identifier or card slug.
        surface: String,
        /// Observed surface temperature [K].
        temp_k: f64,
        /// Hard admissible upper temperature ceiling [K].
        max_safe_temp_k: f64,
    },
    /// Cancellation requested through `Cx`.
    Cancelled,
}

impl From<Cancelled> for KitchenElementError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl fmt::Display for KitchenElementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parameter { name, value } => {
                write!(
                    f,
                    "kitchen element parameter `{name}` out of domain: {value}"
                )
            }
            Self::InvalidPhases { phases } => {
                write!(
                    f,
                    "electrical breaker panel requires 1 or 3 phases, got {phases}"
                )
            }
            Self::StreamBasis(violation) => write!(f, "stream basis violation: {violation}"),
            Self::DatumMismatch { expected, actual } => {
                write!(
                    f,
                    "enthalpy datum mismatch: expected `{expected}`, got `{actual}`"
                )
            }
            Self::ReverseFlowAbsentSpecies {
                superset_slot,
                fraction,
            } => write!(
                f,
                "reverse flow through StreamBasisEmbedder carries nonzero absent species at slot {superset_slot} (fraction {fraction})"
            ),
            Self::VectorLength {
                vector,
                expected,
                actual,
            } => write!(
                f,
                "{vector} length mismatch: expected {expected}, got {actual}"
            ),
            Self::SurfaceCeilingExceeded {
                surface,
                temp_k,
                max_safe_temp_k,
            } => write!(
                f,
                "surface `{surface}` temperature {temp_k:.2} K exceeds hard safe ceiling {max_safe_temp_k:.2} K ({:.2} C)",
                max_safe_temp_k - 273.15
            ),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for KitchenElementError {}

pub(super) fn finite(name: &'static str, value: f64) -> Result<f64, KitchenElementError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(KitchenElementError::Parameter { name, value })
    }
}

pub(super) fn positive(name: &'static str, value: f64) -> Result<f64, KitchenElementError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(KitchenElementError::Parameter { name, value })
    }
}

pub(super) fn non_negative(name: &'static str, value: f64) -> Result<f64, KitchenElementError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(KitchenElementError::Parameter { name, value })
    }
}

pub(super) fn unit_interval(name: &'static str, value: f64) -> Result<f64, KitchenElementError> {
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(KitchenElementError::Parameter { name, value })
    }
}

pub(super) fn temperature(name: &'static str, value_k: f64) -> Result<f64, KitchenElementError> {
    positive(name, value_k)
}

pub(super) fn inputs_finite(values: &[f64]) -> Result<(), KitchenElementError> {
    for &v in values {
        if !v.is_finite() {
            return Err(KitchenElementError::Parameter {
                name: "input",
                value: v,
            });
        }
    }
    Ok(())
}

pub(super) fn check_len(
    vector: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), KitchenElementError> {
    if actual == expected {
        Ok(())
    } else {
        Err(KitchenElementError::VectorLength {
            vector,
            expected,
            actual,
        })
    }
}

/// First-order floating-point roundoff allowance matching `fs-system::elements`.
pub(super) fn roundoff(scale_j: f64) -> f64 {
    64.0 * f64::EPSILON * scale_j.abs()
}

pub(super) fn stable_id(name: &'static str) -> Result<StableId, KitchenElementError> {
    StableId::new(name).map_err(|_| KitchenElementError::Parameter {
        name,
        value: f64::NAN,
    })
}

pub(super) fn heat_port(
    name: &'static str,
    role: PortRole,
) -> Result<PortSpec, KitchenElementError> {
    PortSpec::heat(stable_id(name)?, role).map_err(KitchenElementError::StreamBasis)
}

pub(super) fn electrical_power_port(
    name: &'static str,
    role: PortRole,
) -> Result<PortSpec, KitchenElementError> {
    PortSpec::power(
        stable_id(name)?,
        fs_ports::PortKind::ElectricalVoltageCurrent,
        role,
        NonZeroUsize::MIN,
    )
    .map_err(KitchenElementError::StreamBasis)
}

pub(super) fn signal_in_port(
    name: &'static str,
    width: usize,
) -> Result<PortSpec, KitchenElementError> {
    let nz = NonZeroUsize::new(width).ok_or(KitchenElementError::Parameter {
        name: "signal_in width",
        value: 0.0,
    })?;
    Ok(PortSpec::signal_in(stable_id(name)?, nz))
}

pub(super) fn signal_out_port(
    name: &'static str,
    width: usize,
) -> Result<PortSpec, KitchenElementError> {
    let nz = NonZeroUsize::new(width).ok_or(KitchenElementError::Parameter {
        name: "signal_out width",
        value: 0.0,
    })?;
    Ok(PortSpec::signal_out(stable_id(name)?, nz))
}

/// Neumaier compensated running sum (matching `fs_system::ledger::Sum`)
/// for deterministic rolling utility demand integration.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Sum {
    sum: f64,
    compensation: f64,
}

impl Sum {
    #[inline]
    pub(super) fn add(&mut self, term: f64) {
        let total = self.sum + term;
        if self.sum.abs() >= term.abs() {
            self.compensation += (self.sum - total) + term;
        } else {
            self.compensation += (term - total) + self.sum;
        }
        self.sum = total;
    }

    #[inline]
    pub(super) fn value(&self) -> f64 {
        self.sum + self.compensation
    }

    #[inline]
    pub(super) fn interval_to(self, time_s: f64) -> f64 {
        let mut from_event = self;
        from_event.add(-time_s);
        -from_event.value()
    }
}
