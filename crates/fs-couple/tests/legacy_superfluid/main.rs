//! Consolidated `fs-couple` `legacy_superfluid` legacy tests (bead 3gc12.10.2).
#![cfg(feature = "superfluid")]

#[path = "../legacy/superfluid_caloric.rs"]
mod superfluid_caloric;
#[path = "../legacy/superfluid_connection.rs"]
mod superfluid_connection;
#[path = "../legacy/superfluid_counterflow.rs"]
mod superfluid_counterflow;
#[path = "../legacy/superfluid_counterflow_pair.rs"]
mod superfluid_counterflow_pair;
#[path = "../legacy/superfluid_heat.rs"]
mod superfluid_heat;
#[path = "../legacy/superfluid_piston.rs"]
mod superfluid_piston;
#[path = "../legacy/superfluid_piston_pair.rs"]
mod superfluid_piston_pair;
#[path = "../legacy/superfluid_transport_dissipation.rs"]
mod superfluid_transport_dissipation;
