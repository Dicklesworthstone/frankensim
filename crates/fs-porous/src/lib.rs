#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Conservative 1D `[S]` ALE deformable multiphase reactive porous-media solver,
//! card-driven stiff kinetics, and [`fs_ports::component::Component`] adapter.
//!
//! All coupled cell states and material stream ports share the single absolute
//! `janaf-298.15K-formation` enthalpy datum with single-accounting total
//! enthalpy (zero First-Law double-counting across phase change and reactions).
//! All transcendentals route strictly through [`fs_math::det`].

pub mod adsorption_bed;
pub mod component;
pub mod darcy;
pub mod kinetics;
pub mod solver1d;
#[cfg(feature = "porous-3d")]
pub mod solver3d;
pub mod transport_ladder;

use core::fmt;
use fs_exec::Cancelled;
use fs_ports::component::ContractViolation;
use fs_thermochem::SorptionErrorV1;
use fs_thermochem::caloric::proximate::ProximateErrorV1;

/// Crate version retained in provenance metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Non-waivable food-safety design-screen disclaimer attached to pasteurization
/// and cooling-zone diagnostics.
pub const HACCP_PREOPERATIONAL_DISCLAIMER: &str =
    "PreOperationalDesignScreen/NoRegulatoryCertification";

/// Typed refusal enum for `fs-porous` configuration, kinetics, solver, and
/// component operations.
#[derive(Debug, Clone, PartialEq)]
pub enum PorousError {
    /// Invalid caller configuration, geometry, or parameter domain.
    InvalidConfig {
        /// Parameter or field name that failed validation.
        parameter: &'static str,
        /// Stable diagnostic explanation.
        reason: &'static str,
    },
    /// A required physical scalar was non-finite (`NaN`/`Inf`) or out of bounds.
    InvalidScalar {
        /// Offending physical quantity name.
        quantity: &'static str,
        /// Exact rejected IEEE-754 value.
        value: f64,
        /// Stable diagnostic explanation.
        reason: &'static str,
    },
    /// Invalid or incompatible `fs-matdb` constitutive model card.
    InvalidCard {
        /// Card or parameter context.
        context: &'static str,
        /// Stable diagnostic explanation.
        reason: &'static str,
    },
    /// Moisture sorption isotherm evaluation refused.
    Sorption(SorptionErrorV1),
    /// Choi-Okos proximate or freezing-point evaluation refused.
    Proximate(ProximateErrorV1),
    /// Port contract or stream basis validation refused.
    PortContract(ContractViolation),
    /// Stream total mass rate disagreed with the sum of its carried species rates.
    InconsistentStreamMassFlow {
        /// Port identifier.
        port: &'static str,
        /// Declared total mass flow rate [kg/s].
        declared_total_kg_s: f64,
        /// Sum of carried species mass flow rates [kg/s].
        species_sum_kg_s: f64,
    },
    /// Outgoing boundary or reaction flux would deplete a species inventory below zero.
    DepletedInventory {
        /// Cell index where depletion occurred.
        cell: usize,
        /// Depleted species name.
        species: &'static str,
    },
    /// Implicit thermal or kinetics solver failed to converge within its iteration budget.
    SolverConvergence {
        /// Sub-solver identifier.
        stage: &'static str,
        /// Final residual norm.
        residual: f64,
        /// Required tolerance.
        tolerance: f64,
    },
    /// Non-isobaric boundary/compressibility work exceeded the declared `[S]` gauge limit.
    IsobaricGaugeExceeded {
        /// Audited non-isobaric work bound [J].
        work_bound_j: f64,
        /// Ratio to thermal energy scale.
        work_ratio: f64,
        /// Maximum admitted ratio.
        max_ratio: f64,
    },
    /// Computation was cancelled via [`fs_exec::Cx`].
    Cancelled(Cancelled),
}

impl fmt::Display for PorousError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { parameter, reason } => {
                write!(f, "invalid porous configuration `{parameter}`: {reason}")
            }
            Self::InvalidScalar {
                quantity,
                value,
                reason,
            } => write!(f, "invalid porous scalar `{quantity}` = {value}: {reason}"),
            Self::InvalidCard { context, reason } => {
                write!(
                    f,
                    "invalid porous material/kinetic card `{context}`: {reason}"
                )
            }
            Self::Sorption(err) => write!(f, "porous sorption error: {err}"),
            Self::Proximate(err) => write!(f, "porous proximate error: {err}"),
            Self::PortContract(err) => write!(f, "porous port contract error: {err}"),
            Self::InconsistentStreamMassFlow {
                port,
                declared_total_kg_s,
                species_sum_kg_s,
            } => write!(
                f,
                "stream port `{port}` total mass rate {declared_total_kg_s} kg/s disagrees with \
                 species sum {species_sum_kg_s} kg/s"
            ),
            Self::DepletedInventory { cell, species } => {
                write!(
                    f,
                    "cell {cell} species `{species}` inventory depleted below zero"
                )
            }
            Self::SolverConvergence {
                stage,
                residual,
                tolerance,
            } => write!(
                f,
                "porous `{stage}` solver failed to converge: residual {residual:.3e} > tol \
                 {tolerance:.3e}"
            ),
            Self::IsobaricGaugeExceeded {
                work_bound_j,
                work_ratio,
                max_ratio,
            } => write!(
                f,
                "isobaric [S] enthalpy gauge exceeded: work bound {work_bound_j:.3e} J \
                 (ratio {work_ratio:.3e} > max {max_ratio:.3e})"
            ),
            Self::Cancelled(err) => write!(f, "porous solve cancelled: {err:?}"),
        }
    }
}

impl core::error::Error for PorousError {}

impl From<Cancelled> for PorousError {
    fn from(value: Cancelled) -> Self {
        Self::Cancelled(value)
    }
}

impl From<SorptionErrorV1> for PorousError {
    fn from(value: SorptionErrorV1) -> Self {
        Self::Sorption(value)
    }
}

impl From<ProximateErrorV1> for PorousError {
    fn from(value: ProximateErrorV1) -> Self {
        Self::Proximate(value)
    }
}

impl From<ContractViolation> for PorousError {
    fn from(value: ContractViolation) -> Self {
        Self::PortContract(value)
    }
}

pub use component::{PROBE_COUNT, PorousBody1d, PorousBody1dConfig, PorousBodyState};
pub use kinetics::{
    EggCoagulationCard, FermentationCard, GordonTaylorCard, KineticsPack, KineticsState,
    KineticsStepOutput, MaillardCard, MicrobialSafetyCard, PectinCard, ProteinDenaturationCard,
    StarchKineticsCard, ThermalDegradationCard, crust_crispness_margin_k, gordon_taylor_tg_k,
    integrate_kinetics_subcycled, pasteurization_step_s, rosso_cardinal_factor,
};
pub use solver1d::{
    AleDeformationSpec, BoundaryCondition1d, CapillaryClosureSpec, DriedCrustSpec,
    EnthalpyGaugeContract, FaceFluxMode, Geometry1d, LuikovCouplingSpec, PorousCellState,
    PorousMaterialSpec, PorousSolver1d, PorousState1d, StepConfig1d, StepReceipt1d,
};
#[cfg(feature = "porous-3d")]
pub use solver3d::{
    AnisotropicDeformationSpec, AspectRatioBandConfig, AspectRatioDeltaSample, BoundaryCondition3d,
    CoupledPanPorous3dDriver, CoupledPanStepReceipt, CurlingMetrics, DeformationTensor3d,
    Geometry3d, ModelFormRefusalThresholds, PROBE_COUNT_3D, PanSubstrate3dConfig,
    PanSubstrate3dState, PorousBody3d, PorousBody3dConfig, PorousBody3dState, PorousSolver3d,
    PorousState3d, RefusalBandReport, StepConfig3d, StepReceipt3d,
    extract_aspect_ratio_refusal_bands,
};
