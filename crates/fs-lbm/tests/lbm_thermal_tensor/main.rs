//! Consolidated `fs-lbm` `lbm_thermal_tensor` integration tests (bead 3gc12.10.2).

#[path = "../buoyancy_quadrature.rs"]
mod buoyancy_quadrature;
#[path = "../compact_contacts.rs"]
mod compact_contacts;
#[path = "../compact_material_storage.rs"]
mod compact_material_storage;
#[path = "../conjugate.rs"]
mod conjugate;
#[path = "../conjugate_heat_capacity_table.rs"]
mod conjugate_heat_capacity_table;
#[path = "../directional_buoyancy.rs"]
mod directional_buoyancy;
#[path = "../exponential_convection.rs"]
mod exponential_convection;
#[path = "../finite_thermal_walls.rs"]
mod finite_thermal_walls;
#[path = "../gas_material_consistency.rs"]
mod gas_material_consistency;
#[path = "../local_thermal_transport.rs"]
mod local_thermal_transport;
#[path = "../native_implicit_buoyancy.rs"]
mod native_implicit_buoyancy;
#[path = "../radiative_convection_closure.rs"]
mod radiative_convection_closure;
#[path = "../radiative_surroundings.rs"]
mod radiative_surroundings;
#[path = "../species_enthalpy_gas.rs"]
mod species_enthalpy_gas;
#[path = "../temperature_convection.rs"]
mod temperature_convection;
#[path = "../tensor_conduction.rs"]
mod tensor_conduction;
#[path = "../tensor_nonlinear.rs"]
mod tensor_nonlinear;
#[path = "../tensor_nonlinear_sdirk.rs"]
mod tensor_nonlinear_sdirk;
#[path = "../tensor_nonlinear_transient.rs"]
mod tensor_nonlinear_transient;
#[path = "../tensor_sdirk.rs"]
mod tensor_sdirk;
#[path = "../tensor_source_contact.rs"]
mod tensor_source_contact;
#[path = "../tensor_transient.rs"]
mod tensor_transient;
#[path = "../thermal_face_contacts.rs"]
mod thermal_face_contacts;
#[path = "../thermal_sources.rs"]
mod thermal_sources;
#[path = "../thermal_spatial_walls.rs"]
mod thermal_spatial_walls;
