//! Consolidated `fs-couple` `fluids_radiation_render` integration tests (bead 3gc12.10.2).

#[path = "../accelerating_quadrupole_pcm.rs"]
mod accelerating_quadrupole_pcm;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../bakeoff_brass.rs"]
mod bakeoff_brass;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../bakeoff_dispersion.rs"]
mod bakeoff_dispersion;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../bakeoff_felt.rs"]
mod bakeoff_felt;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../bakeoff_fracdelay.rs"]
mod bakeoff_fracdelay;
#[cfg(feature = "frozen-audio-unreached")]
#[path = "../bakeoff_string.rs"]
mod bakeoff_string;
#[path = "../capillary_modal.rs"]
mod capillary_modal;
#[path = "../condensing_gas_thermal.rs"]
mod condensing_gas_thermal;
#[path = "../equilibrium_constraints.rs"]
mod equilibrium_constraints;
#[path = "../equilibrium_design.rs"]
mod equilibrium_design;
#[path = "../equilibrium_design_file.rs"]
mod equilibrium_design_file;
#[path = "../equilibrium_forward.rs"]
mod equilibrium_forward;
#[path = "../equilibrium_forward_responses.rs"]
mod equilibrium_forward_responses;
#[path = "../equilibrium_observations.rs"]
mod equilibrium_observations;
#[path = "../equilibrium_playback.rs"]
mod equilibrium_playback;
#[path = "../equilibrium_sensitivity.rs"]
mod equilibrium_sensitivity;
#[path = "../fluid_region_acoustics.rs"]
mod fluid_region_acoustics;
#[path = "../gas_direction_amount.rs"]
mod gas_direction_amount;
#[path = "../gas_direction_amount_forced_jet.rs"]
mod gas_direction_amount_forced_jet;
#[path = "../gas_piston_graph.rs"]
mod gas_piston_graph;
#[path = "../gas_source_packet.rs"]
mod gas_source_packet;
#[path = "../moving_force_field.rs"]
mod moving_force_field;
#[path = "../moving_monopole_field.rs"]
mod moving_monopole_field;
#[path = "../moving_pressure_frames.rs"]
mod moving_pressure_frames;
#[path = "../moving_pressure_history.rs"]
mod moving_pressure_history;
#[path = "../moving_quadrupole_fields.rs"]
mod moving_quadrupole_fields;
#[path = "../moving_quadrupole_pcm.rs"]
mod moving_quadrupole_pcm;
#[path = "../moving_receiver_force_field.rs"]
mod moving_receiver_force_field;
#[path = "../moving_receiver_pressure.rs"]
mod moving_receiver_pressure;
#[path = "../moving_reflected_quadrupole.rs"]
mod moving_reflected_quadrupole;
#[path = "../music_render_attached_gas.rs"]
mod music_render_attached_gas;
#[path = "../music_render_cli.rs"]
mod music_render_cli;
#[path = "../music_render_contact.rs"]
mod music_render_contact;
#[path = "../music_render_coupled.rs"]
mod music_render_coupled;
#[path = "../music_render_decimated.rs"]
mod music_render_decimated;
#[path = "../music_render_dg_steady.rs"]
mod music_render_dg_steady;
#[path = "../music_render_free_mass.rs"]
mod music_render_free_mass;
#[path = "../music_render_modal_gas.rs"]
mod music_render_modal_gas;
#[path = "../music_render_model.rs"]
mod music_render_model;
#[path = "../music_render_multi_contact.rs"]
mod music_render_multi_contact;
#[path = "../music_render_plate.rs"]
mod music_render_plate;
#[path = "../music_render_preload.rs"]
mod music_render_preload;
#[path = "../music_render_stream.rs"]
mod music_render_stream;
#[path = "../music_render_supported_mass.rs"]
mod music_render_supported_mass;
#[path = "../porous_interior.rs"]
mod porous_interior;
#[path = "../pressure_ensemble.rs"]
mod pressure_ensemble;
#[path = "../reactive_isobaric.rs"]
mod reactive_isobaric;
#[path = "../reactive_isobaric_heat.rs"]
mod reactive_isobaric_heat;
#[path = "../reactive_mechanism.rs"]
mod reactive_mechanism;
#[path = "../reactive_moving_gas.rs"]
mod reactive_moving_gas;
#[path = "../reactive_subcycling.rs"]
mod reactive_subcycling;
#[path = "../render_blocks.rs"]
mod render_blocks;
#[path = "../render_budget_lane.rs"]
mod render_budget_lane;
#[path = "../render_schedule.rs"]
mod render_schedule;
#[path = "../uniform_flow_trajectory_history.rs"]
mod uniform_flow_trajectory_history;
#[path = "../wav_stream.rs"]
mod wav_stream;
