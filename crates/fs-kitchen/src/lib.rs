//! Commercial kitchen domain `Component`s: T1/T2 dynamic interface elements,
//! hysteretic safety interlocks, and electrical/gas utility network components
//! (KM6.1b / `frankensim-kdt-root-pgmp3.7.2`, extracted from `fs-system` under
//! bead `frankensim-rc-1109-root-3gc12.10.6` to keep the composition kernel
//! strictly domain-neutral).
//!
//! All 9 components implement [`fs_ports::component::Component`] and
//! [`fs_ports::component::PortTangent`], use `fs_math::det` transcendentals
//! exclusively (zero `.powi`/`.powf`/libm method calls), declare self-contained
//! literal [`fs_exec::solver::snapshot_v2::StateIdentityCharterV2`] values,
//! and obey `#![deny(unsafe_code)]`.

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod common;
/// T1/T2 dynamic thermal, stream, basis-embedding, and enthalpy-datum elements.
pub mod dynamic;
/// External plugin registration into `fs_system::lowering::LoweringRegistry`.
#[cfg(feature = "lowering")]
pub mod lowering;
/// Hysteretic thermal and dry-boil safety interlock components.
pub mod safety;
/// Commercial electrical breaker, utility demand meter, and fuel-gas manifold components.
pub mod utilities;

pub use common::KitchenElementError;
use common::{
    Sum, check_len, finite, heat_port, inputs_finite, non_negative, positive, roundoff,
    signal_in_port, signal_out_port, stable_id, temperature, unit_interval,
};
pub use dynamic::{
    EnthalpyDatumAdapter, H2O_IF97_TO_JANAF_298K_J_KG, ModulatedConductance, PourValve,
    StreamBasisEmbedder,
};
pub use safety::{
    DryBoilCutoff, DryBoilState, HighLimitState, HighLimitThermostat, UL197_FRYER_HIGH_LIMIT_K,
};
pub use utilities::{
    BreakerPanelComponent, BreakerPanelState, GasFuel, GasManifoldComponent, GasManifoldState,
    INCHES_WC_TO_PA, NG_THERMS_PER_M3, UtilityDemandMeterComponent, UtilityDemandMeterState,
};
