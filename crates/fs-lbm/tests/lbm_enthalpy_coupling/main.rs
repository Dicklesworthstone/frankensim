//! Consolidated `fs-lbm` `lbm_enthalpy_coupling` integration tests (bead 3gc12.10.2).

#[path = "../cross_discretisation_diffusion.rs"]
mod cross_discretisation_diffusion;
#[path = "../flow_enthalpy.rs"]
mod flow_enthalpy;
#[path = "../joule_enthalpy.rs"]
mod joule_enthalpy;
#[path = "../joule_enthalpy_composed.rs"]
mod joule_enthalpy_composed;
#[path = "../joule_enthalpy_interfaces.rs"]
mod joule_enthalpy_interfaces;
#[path = "../joule_enthalpy_material.rs"]
mod joule_enthalpy_material;
#[path = "../joule_enthalpy_open_interfaces.rs"]
mod joule_enthalpy_open_interfaces;
#[path = "../joule_enthalpy_sourced_interfaces.rs"]
mod joule_enthalpy_sourced_interfaces;
#[path = "../joule_enthalpy_transport.rs"]
mod joule_enthalpy_transport;
#[path = "../liquid_flow_enthalpy.rs"]
mod liquid_flow_enthalpy;
#[path = "../tensor_caloric_adaptive.rs"]
mod tensor_caloric_adaptive;
#[path = "../tensor_caloric_electrothermal.rs"]
mod tensor_caloric_electrothermal;
#[path = "../tensor_caloric_electrothermal_adaptive.rs"]
mod tensor_caloric_electrothermal_adaptive;
#[path = "../tensor_caloric_phase_conductivity.rs"]
mod tensor_caloric_phase_conductivity;
#[path = "../tensor_caloric_radiation.rs"]
mod tensor_caloric_radiation;
#[path = "../tensor_nonlinear_enthalpy.rs"]
mod tensor_nonlinear_enthalpy;
