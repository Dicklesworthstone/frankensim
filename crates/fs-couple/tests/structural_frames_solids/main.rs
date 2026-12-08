//! Consolidated `fs-couple` `structural_frames_solids` integration tests (bead 3gc12.10.2).

#[path = "../coating_dynamic_poles.rs"]
mod coating_dynamic_poles;
#[path = "../coating_dynamic_response.rs"]
mod coating_dynamic_response;
#[path = "../coating_harmonic.rs"]
mod coating_harmonic;
#[path = "../coating_poles.rs"]
mod coating_poles;
#[path = "../coating_shell.rs"]
mod coating_shell;
#[path = "../coating_strain.rs"]
mod coating_strain;
#[path = "../finite_plastic_enthalpy.rs"]
mod finite_plastic_enthalpy;
#[path = "../finite_porous_enthalpy.rs"]
mod finite_porous_enthalpy;
#[path = "../finite_solid.rs"]
mod finite_solid;
#[path = "../finite_thermoelastic_coefficients.rs"]
mod finite_thermoelastic_coefficients;
#[path = "../frame_assembly_thermal.rs"]
mod frame_assembly_thermal;
#[path = "../frame_electrical_thermal.rs"]
mod frame_electrical_thermal;
#[path = "../frame_fluid_regions.rs"]
mod frame_fluid_regions;
#[path = "../frame_vibration.rs"]
mod frame_vibration;
#[path = "../frame_vibration_material.rs"]
mod frame_vibration_material;
#[path = "../frame_vibration_thermal.rs"]
mod frame_vibration_thermal;
#[path = "../rigid_acoustic_history.rs"]
mod rigid_acoustic_history;
#[path = "../rigid_directional_heat.rs"]
mod rigid_directional_heat;
#[path = "../rigid_layer_contact.rs"]
mod rigid_layer_contact;
#[path = "../rigid_mindlin_heat.rs"]
mod rigid_mindlin_heat;
#[path = "../shell_solid_crosscheck.rs"]
mod shell_solid_crosscheck;
#[path = "../shell_solid_ties.rs"]
mod shell_solid_ties;
#[path = "../solid_creep_enthalpy.rs"]
mod solid_creep_enthalpy;
#[path = "../solid_creep_plastic_enthalpy.rs"]
mod solid_creep_plastic_enthalpy;
#[path = "../solid_enthalpy.rs"]
mod solid_enthalpy;
#[path = "../solid_fidelity.rs"]
mod solid_fidelity;
#[path = "../solid_gravity.rs"]
mod solid_gravity;
#[cfg(feature = "frozen-thermo-solids")]
#[path = "../solid_plastic_material_transport.rs"]
mod solid_plastic_material_transport;
#[path = "../solid_reactive_gas.rs"]
mod solid_reactive_gas;
#[path = "../tensor_material_prepared.rs"]
mod tensor_material_prepared;
#[path = "../tensor_material_prepared_affine.rs"]
mod tensor_material_prepared_affine;
#[path = "../tensor_material_prepared_rebind.rs"]
mod tensor_material_prepared_rebind;
#[path = "../tensor_material_prepared_tones.rs"]
mod tensor_material_prepared_tones;
#[path = "../tensor_material_source.rs"]
mod tensor_material_source;
#[path = "../tensor_shell_illumination.rs"]
mod tensor_shell_illumination;
#[path = "../tensor_shell_interior.rs"]
mod tensor_shell_interior;
#[path = "../tensor_shell_interior_exterior.rs"]
mod tensor_shell_interior_exterior;
#[path = "../tensor_shell_radiation.rs"]
mod tensor_shell_radiation;
#[path = "../tensor_shell_radiation_open.rs"]
mod tensor_shell_radiation_open;
#[path = "../tensor_solid.rs"]
mod tensor_solid;
#[path = "../tensor_solid_prepared.rs"]
mod tensor_solid_prepared;
#[path = "../tensor_solid_thermal.rs"]
mod tensor_solid_thermal;
