//! Consolidated `fs-material` `viscoelasticity` integration tests (bead 3gc12.10.2).

#[path = "../creep_recovery.rs"]
mod creep_recovery;
#[path = "../creep_recovery_plastic.rs"]
mod creep_recovery_plastic;
#[path = "../creep_recovery_plastic_uniaxial.rs"]
mod creep_recovery_plastic_uniaxial;
#[path = "../creep_recovery_thermal_uniaxial.rs"]
mod creep_recovery_thermal_uniaxial;
#[path = "../creep_recovery_uniaxial.rs"]
mod creep_recovery_uniaxial;
#[path = "../hysteresis_source.rs"]
mod hysteresis_source;
#[path = "../plane_stress_viscosity.rs"]
mod plane_stress_viscosity;
#[path = "../prony_tensor.rs"]
mod prony_tensor;
#[path = "../prony_tensor_cache.rs"]
mod prony_tensor_cache;
#[path = "../prony_tensor_lowering.rs"]
mod prony_tensor_lowering;
#[path = "../prony_tensor_psd.rs"]
mod prony_tensor_psd;
#[path = "../relaxation_absorption.rs"]
mod relaxation_absorption;
#[path = "../relaxation_input.rs"]
mod relaxation_input;
#[path = "../supported_viscoelastic_heating.rs"]
mod supported_viscoelastic_heating;
#[path = "../tensor_prony_normal_stress_harmonic.rs"]
mod tensor_prony_normal_stress_harmonic;
#[path = "../thermovisco_heat_feedback.rs"]
mod thermovisco_heat_feedback;
#[path = "../thermovisco_source.rs"]
mod thermovisco_source;
#[path = "../thermovisco_temperature_shift.rs"]
mod thermovisco_temperature_shift;
#[path = "../thermoviscous_fluid.rs"]
mod thermoviscous_fluid;
#[path = "../vector_hysteresis_rate.rs"]
mod vector_hysteresis_rate;
#[path = "../visco_frequency.rs"]
mod visco_frequency;
#[path = "../visco_harmonic_causal.rs"]
mod visco_harmonic_causal;
#[path = "../visco_harmonic_material.rs"]
mod visco_harmonic_material;
#[path = "../visco_harmonic_spectrum.rs"]
mod visco_harmonic_spectrum;
#[path = "../visco_harmonic_thermal_admission.rs"]
mod visco_harmonic_thermal_admission;
#[path = "../visco_harmonic_window.rs"]
mod visco_harmonic_window;
#[path = "../visco_history_fit.rs"]
mod visco_history_fit;
#[path = "../visco_hyperelastic.rs"]
mod visco_hyperelastic;
#[path = "../visco_incremental.rs"]
mod visco_incremental;
#[path = "../visco_kelvin_plane_stress_harmonic.rs"]
mod visco_kelvin_plane_stress_harmonic;
#[path = "../visco_membrane.rs"]
mod visco_membrane;
#[path = "../visco_membrane_reference.rs"]
mod visco_membrane_reference;
#[path = "../visco_plane_frequency.rs"]
mod visco_plane_frequency;
#[path = "../visco_plane_harmonic.rs"]
mod visco_plane_harmonic;
#[path = "../visco_plane_stress.rs"]
mod visco_plane_stress;
#[path = "../visco_plane_stress_causal.rs"]
mod visco_plane_stress_causal;
#[path = "../visco_plane_stress_reference_change.rs"]
mod visco_plane_stress_reference_change;
#[path = "../visco_plane_stress_spectrum.rs"]
mod visco_plane_stress_spectrum;
#[path = "../visco_ramp_energy.rs"]
mod visco_ramp_energy;
#[path = "../visco_ramp_sensitivity.rs"]
mod visco_ramp_sensitivity;
#[path = "../visco_reference.rs"]
mod visco_reference;
#[path = "../visco_reference_change.rs"]
mod visco_reference_change;
#[path = "../visco_relaxed_initial.rs"]
mod visco_relaxed_initial;
#[path = "../visco_remainder.rs"]
mod visco_remainder;
#[path = "../visco_source.rs"]
mod visco_source;
#[path = "../visco_stress_control.rs"]
mod visco_stress_control;
#[path = "../visco_tensor_control_tangent.rs"]
mod visco_tensor_control_tangent;
#[path = "../visco_tensor_history_fit.rs"]
mod visco_tensor_history_fit;
#[path = "../visco_tensor_kelvin_control.rs"]
mod visco_tensor_kelvin_control;
#[path = "../visco_tensor_mixed_control.rs"]
mod visco_tensor_mixed_control;
#[path = "../visco_tensor_sensitivity.rs"]
mod visco_tensor_sensitivity;
#[path = "../visco_tensor_stress_control.rs"]
mod visco_tensor_stress_control;
#[path = "../visco_tensor_thermal_control.rs"]
mod visco_tensor_thermal_control;
#[path = "../visco_thermoelastic.rs"]
mod visco_thermoelastic;
#[path = "../viscoelastic_acoustic_heating.rs"]
mod viscoelastic_acoustic_heating;
#[path = "../viscoelastic_acoustic_interface.rs"]
mod viscoelastic_acoustic_interface;
#[path = "../viscoelastic_acoustic_layer.rs"]
mod viscoelastic_acoustic_layer;
#[path = "../viscoelastic_acoustic_layers.rs"]
mod viscoelastic_acoustic_layers;
#[path = "../viscoelastic_acoustic_slab.rs"]
mod viscoelastic_acoustic_slab;
