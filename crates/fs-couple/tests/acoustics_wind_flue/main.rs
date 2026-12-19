//! Consolidated `fs-couple` `acoustics_wind_flue` integration tests (bead 3gc12.10.2).

#[path = "../acoustic_assembly.rs"]
mod acoustic_assembly;
#[path = "../acoustic_energy_transport.rs"]
mod acoustic_energy_transport;
#[path = "../aperture_loss.rs"]
mod aperture_loss;
#[path = "../aperture_network.rs"]
mod aperture_network;
#[path = "../aperture_tube.rs"]
mod aperture_tube;
#[path = "../aperture_wall.rs"]
mod aperture_wall;
#[path = "../baffled_environment.rs"]
mod baffled_environment;
#[path = "../cavity_exchange.rs"]
mod cavity_exchange;
#[path = "../cavity_material_wall.rs"]
mod cavity_material_wall;
#[path = "../cavity_network.rs"]
mod cavity_network;
#[path = "../channel_gas.rs"]
mod channel_gas;
#[path = "../channel_material.rs"]
mod channel_material;
#[path = "../channel_wall_harmonic.rs"]
mod channel_wall_harmonic;
#[path = "../channel_wall_motion.rs"]
mod channel_wall_motion;
#[path = "../circular_channel.rs"]
mod circular_channel;
#[path = "../contraction_loss.rs"]
mod contraction_loss;
#[path = "../cylindrical_cavity.rs"]
mod cylindrical_cavity;
#[path = "../dg_closed_branches.rs"]
mod dg_closed_branches;
#[path = "../dg_finite_gas.rs"]
mod dg_finite_gas;
#[path = "../dg_gas_rebind.rs"]
mod dg_gas_rebind;
#[path = "../dg_steady_gas.rs"]
mod dg_steady_gas;
#[path = "../duct_harmonic.rs"]
mod duct_harmonic;
#[path = "../duct_pressure_packets.rs"]
mod duct_pressure_packets;
#[path = "../dynamic_aperture.rs"]
mod dynamic_aperture;
#[path = "../flue_aperture_flow_tap.rs"]
mod flue_aperture_flow_tap;
#[path = "../flue_contraction.rs"]
mod flue_contraction;
#[path = "../flue_gates.rs"]
mod flue_gates;
#[path = "../flue_jet_phase.rs"]
mod flue_jet_phase;
#[path = "../flue_nolle_loop.rs"]
mod flue_nolle_loop;
#[path = "../flue_upstream_airway.rs"]
mod flue_upstream_airway;
#[path = "../flue_window_mass.rs"]
mod flue_window_mass;
#[path = "../flue_windway.rs"]
mod flue_windway;
#[path = "../flute_d4_forced_jet_momentum_card.rs"]
mod flute_d4_forced_jet_momentum_card;
#[path = "../flute_d4_onset_card.rs"]
mod flute_d4_onset_card;
#[path = "../flute_g4_extrap_card.rs"]
mod flute_g4_extrap_card;
#[path = "../fractional_flue.rs"]
mod fractional_flue;
#[path = "../fractional_tubes.rs"]
mod fractional_tubes;
#[path = "../fractional_viscothermal.rs"]
mod fractional_viscothermal;
#[path = "../jet_forcing_area_card.rs"]
mod jet_forcing_area_card;
#[path = "../jet_length_track.rs"]
mod jet_length_track;
#[path = "../jet_spreading_card.rs"]
mod jet_spreading_card;
#[path = "../jet_swing_limit_card.rs"]
mod jet_swing_limit_card;
#[path = "../modal_aperture.rs"]
mod modal_aperture;
#[path = "../modal_cavity_impact.rs"]
mod modal_cavity_impact;
#[path = "../multi_opening_counterflow.rs"]
mod multi_opening_counterflow;
#[path = "../music_render_wind.rs"]
mod music_render_wind;
#[path = "../opposed_plate_aperture.rs"]
mod opposed_plate_aperture;
#[path = "../outlet_mutual_card.rs"]
mod outlet_mutual_card;
#[path = "../outlet_mutual_golden.rs"]
mod outlet_mutual_golden;
#[path = "../plate_aperture.rs"]
mod plate_aperture;
#[path = "../reciprocal_cavity.rs"]
mod reciprocal_cavity;
#[path = "../reed_gas_mixture.rs"]
mod reed_gas_mixture;
#[path = "../reed_newton_fusion.rs"]
mod reed_newton_fusion;
#[path = "../reed_performance.rs"]
mod reed_performance;
#[path = "../slit_channel.rs"]
mod slit_channel;
#[path = "../two_sided_aperture.rs"]
mod two_sided_aperture;
#[path = "../two_sided_pressure.rs"]
mod two_sided_pressure;
#[path = "../two_sided_radiation_multirate.rs"]
mod two_sided_radiation_multirate;
#[path = "../viscous_aperture.rs"]
mod viscous_aperture;
#[path = "../vowel_gates.rs"]
mod vowel_gates;
#[path = "../wind_junction_gate.rs"]
mod wind_junction_gate;
#[path = "../wind_radiation_multirate.rs"]
mod wind_radiation_multirate;
#[path = "../winding_enthalpy.rs"]
mod winding_enthalpy;
