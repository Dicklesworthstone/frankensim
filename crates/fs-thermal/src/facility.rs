//! Universal thermal/fluid interface, hysteretic safety-interlock, and
//! electrical/gas utility-network `Component`s.
//!
//! Consolidated from the legacy single-domain `fs-kitchen` crate into L3
//! `fs-thermal` so every building, industrial, commercial, and laboratory
//! facility model shares the same domain-neutral `Component` building blocks:
//!
//! - [`dynamic`]: modulated thermal conductance, controlled pour/flow valve,
//!   stream-basis embedder, and enthalpy datum adapter.
//! - [`safety`]: hysteretic high-limit thermal cutout and dry-boil safety
//!   interlock.
//! - [`utilities`]: electrical breaker panel, utility demand meter, and
//!   fuel-gas distribution manifold.
//!
//! All 9 components implement [`fs_ports::component::Component`] and
//! [`fs_ports::component::PortTangent`], use `fs_math::det` transcendentals
//! exclusively, declare self-contained literal
//! [`fs_exec::solver::snapshot_v2::StateIdentityCharterV2`] values, and obey
//! `#![deny(unsafe_code)]`.

mod common;
/// T1/T2 dynamic thermal, stream, basis-embedding, and enthalpy-datum elements.
pub mod dynamic;
/// Hysteretic thermal and dry-boil safety interlock components.
pub mod safety;
/// Electrical breaker, utility demand meter, and fuel-gas manifold components.
pub mod utilities;
/// First-law-closed thermal appliance components (dish booster, circulated water
/// bath, impinging-jet air fryer, dual-sided radiant toaster, and pan-surface
/// thermal safety gate) plus shared Martin (1977) impinging-jet heat transfer.
pub mod appliances;

pub use appliances::{
    AirFryerCavityComponent, AirFryerCavityConfig, AirFryerCavityState,
    DishBoosterTankComponent, DishBoosterTankConfig, DishBoosterTankState,
    NSF3_SANITIZING_RINSE_MIN_K, PTFE_MAX_SAFE_TEMP_K, PanSurfaceSafetyGate,
    PanSurfaceSafetyMode, PanSurfaceSafetyState, RadiantToasterComponent, RadiantToasterConfig,
    RadiantToasterState, TIN_LINED_COPPER_MAX_SAFE_TEMP_K, WaterBathCirculatorComponent,
    WaterBathCirculatorConfig, WaterBathCirculatorState, martin_1977_round_nozzle_array_nu,
    martin_1977_single_round_nozzle_nu, parallel_rectangles_view_factor,
};
pub use common::{KitchenElementError as FacilityElementError, KitchenElementError};
use common::{
    Sum, check_len, electrical_power_port, finite, heat_port, inputs_finite, non_negative,
    positive, roundoff, signal_in_port, signal_out_port, stable_id, temperature, unit_interval,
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
