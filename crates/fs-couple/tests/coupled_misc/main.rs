//! Consolidated `fs-couple` `coupled_misc` integration tests (bead 3gc12.10.2).

#[path = "../anisotropic_conduction_enthalpy.rs"]
mod anisotropic_conduction_enthalpy;
#[path = "../annular_channel.rs"]
mod annular_channel;
#[path = "../articulated_acoustic_history.rs"]
mod articulated_acoustic_history;
#[path = "../articulated_friction_heat.rs"]
mod articulated_friction_heat;
#[path = "../asymmetric_circular_contact_line_modal.rs"]
mod asymmetric_circular_contact_line_modal;
#[path = "../axisymmetric_contact_line_modal.rs"]
mod axisymmetric_contact_line_modal;
#[path = "../bem_harmonic_pressure.rs"]
mod bem_harmonic_pressure;
#[path = "../broadband_modal_transfer.rs"]
mod broadband_modal_transfer;
#[path = "../cane_reed_card.rs"]
mod cane_reed_card;
#[path = "../closed_loop_radiation.rs"]
mod closed_loop_radiation;
#[path = "../commutated_converter_enthalpy.rs"]
mod commutated_converter_enthalpy;
#[path = "../concentric_material.rs"]
mod concentric_material;
#[path = "../concentric_thermal.rs"]
mod concentric_thermal;
#[path = "../constitutive_graph.rs"]
mod constitutive_graph;
#[path = "../continuous_modal_line.rs"]
mod continuous_modal_line;
#[path = "../continuous_modal_scattering.rs"]
mod continuous_modal_scattering;
#[path = "../convergence_ladder.rs"]
mod convergence_ladder;
#[path = "../converter_enthalpy.rs"]
mod converter_enthalpy;
#[path = "../couple.rs"]
mod couple;
#[path = "../cross_isa_golden.rs"]
mod cross_isa_golden;
#[path = "../curved_pressure_history.rs"]
mod curved_pressure_history;
#[path = "../decimated_render.rs"]
mod decimated_render;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../description_validate.rs"]
mod description_validate;
#[path = "../dry_humid_gas.rs"]
mod dry_humid_gas;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../electric_chain.rs"]
mod electric_chain;
#[path = "../exterior_observer.rs"]
mod exterior_observer;
#[path = "../felt_hammer_island.rs"]
mod felt_hammer_island;
#[path = "../floating_termination.rs"]
mod floating_termination;
#[path = "../force_schedule.rs"]
mod force_schedule;
#[path = "../forced_jet_exit_card.rs"]
mod forced_jet_exit_card;
#[path = "../gesture_schedule.rs"]
mod gesture_schedule;
#[path = "../glue_interface.rs"]
mod glue_interface;
#[path = "../gt_s1_plate_radiation_q.rs"]
mod gt_s1_plate_radiation_q;
#[path = "../hb_gates.rs"]
mod hb_gates;
#[path = "../heterogeneous_acoustics.rs"]
mod heterogeneous_acoustics;
#[path = "../hex_plastic_enthalpy.rs"]
mod hex_plastic_enthalpy;
#[path = "../inelastic_impact.rs"]
mod inelastic_impact;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../integrator_warping_audit.rs"]
mod integrator_warping_audit;
#[path = "../iqn_ils.rs"]
mod iqn_ils;
#[path = "../isostatic_contact_preload.rs"]
mod isostatic_contact_preload;
#[path = "../joint_friction_heat.rs"]
mod joint_friction_heat;
#[path = "../joint_friction_heat_trajectory.rs"]
mod joint_friction_heat_trajectory;
#[path = "../joint_stiction_heat.rs"]
mod joint_stiction_heat;
#[path = "../listening_receipt_mint.rs"]
mod listening_receipt_mint;
#[path = "../loaded_free_bar.rs"]
mod loaded_free_bar;
#[path = "../magnetostrictive.rs"]
mod magnetostrictive;
#[path = "../matched_evanescent.rs"]
mod matched_evanescent;
#[path = "../measured_string_bank.rs"]
mod measured_string_bank;
#[path = "../molecular_reed_performance.rs"]
mod molecular_reed_performance;
#[path = "../momentum_drive_card.rs"]
mod momentum_drive_card;
#[path = "../motor_enthalpy.rs"]
mod motor_enthalpy;
#[path = "../multiple_capillary_modal.rs"]
mod multiple_capillary_modal;
#[path = "../network_aperture.rs"]
mod network_aperture;
#[path = "../normal_viscous_duct_wall.rs"]
mod normal_viscous_duct_wall;
#[path = "../normal_viscous_wall_updates.rs"]
mod normal_viscous_wall_updates;
#[path = "../nsf_finite_reservoir.rs"]
mod nsf_finite_reservoir;
#[path = "../nsf_reservoir_observation.rs"]
mod nsf_reservoir_observation;
#[path = "../orthotropic_duct_wall.rs"]
mod orthotropic_duct_wall;
#[path = "../orthotropic_wind_input.rs"]
mod orthotropic_wind_input;
#[path = "../pan_pipes_wlh_cards.rs"]
mod pan_pipes_wlh_cards;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../per_note_rule.rs"]
mod per_note_rule;
#[cfg(feature = "frozen-orbit")]
#[path = "../phs_harmonic_acoustic.rs"]
mod phs_harmonic_acoustic;
#[path = "../physical_duct_assembly.rs"]
mod physical_duct_assembly;
#[path = "../physical_ode_duct_pressure.rs"]
mod physical_ode_duct_pressure;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../pickup_field.rs"]
mod pickup_field;
#[path = "../power_law_film_heat.rs"]
mod power_law_film_heat;
#[path = "../preset_cards.rs"]
mod preset_cards;
#[path = "../pressure_driven_gas.rs"]
mod pressure_driven_gas;
#[path = "../rational_modal_analysis.rs"]
mod rational_modal_analysis;
#[path = "../rational_modal_mixed.rs"]
mod rational_modal_mixed;
#[path = "../reflected_moving_receiver_pressure.rs"]
mod reflected_moving_receiver_pressure;
#[path = "../reflected_pressure_history.rs"]
mod reflected_pressure_history;
#[path = "../regional_network.rs"]
mod regional_network;
#[path = "../relative_acoustic_history.rs"]
mod relative_acoustic_history;
#[path = "../relative_doppler_history.rs"]
mod relative_doppler_history;
#[path = "../rotor_enthalpy.rs"]
mod rotor_enthalpy;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../selector_gates.rs"]
mod selector_gates;
#[path = "../shared_cavity_impulse.rs"]
mod shared_cavity_impulse;
#[path = "../simplification_equivalence.rs"]
mod simplification_equivalence;
#[path = "../sparse_phs.rs"]
mod sparse_phs;
#[path = "../sphere_plane_friction_heat.rs"]
mod sphere_plane_friction_heat;
#[path = "../stationary_equilibrium.rs"]
mod stationary_equilibrium;
#[path = "../stress_quadrupole_scattering.rs"]
mod stress_quadrupole_scattering;
#[path = "../supported_free_preload.rs"]
mod supported_free_preload;
#[path = "../tin_whistle_fl7a_cards.rs"]
mod tin_whistle_fl7a_cards;
#[path = "../tone_hole_flange.rs"]
mod tone_hole_flange;
#[path = "../transient_quadrupole_pcm.rs"]
mod transient_quadrupole_pcm;
#[path = "../upper_row_forms.rs"]
mod upper_row_forms;
