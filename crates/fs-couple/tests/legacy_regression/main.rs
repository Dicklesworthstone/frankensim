//! Consolidated `fs-couple` default-feature legacy regression tests (bead 3gc12.10.2).

#[path = "../legacy/bem_pole_response.rs"]
mod bem_pole_response;
#[path = "../legacy/body_prestress.rs"]
mod body_prestress;
#[path = "../legacy/bridge_electrical_contacts.rs"]
mod bridge_electrical_contacts;
#[path = "../legacy/bridge_electrical_growth.rs"]
mod bridge_electrical_growth;
#[path = "../legacy/bridge_electrothermal.rs"]
mod bridge_electrothermal;
#[path = "../legacy/bridge_enthalpy.rs"]
mod bridge_enthalpy;
#[path = "../legacy/bridge_enthalpy_growth.rs"]
mod bridge_enthalpy_growth;
#[path = "../legacy/bridge_heat_growth.rs"]
mod bridge_heat_growth;
#[path = "../legacy/bridge_heat_network.rs"]
mod bridge_heat_network;
#[path = "../legacy/bubble_compact_source.rs"]
mod bubble_compact_source;
#[path = "../legacy/cavitation_cluster.rs"]
mod cavitation_cluster;
#[path = "../legacy/cut_thermoelastic.rs"]
mod cut_thermoelastic;
#[path = "../legacy/elastic_reflection.rs"]
mod elastic_reflection;
#[path = "../legacy/electrostatic_loads.rs"]
mod electrostatic_loads;
#[path = "../legacy/electrostatic_motion.rs"]
mod electrostatic_motion;
#[path = "../legacy/equilibrium_rocket.rs"]
mod equilibrium_rocket;
#[path = "../legacy/evaporating_liquid_gas.rs"]
mod evaporating_liquid_gas;
#[path = "../legacy/frame_enthalpy.rs"]
mod frame_enthalpy;
#[path = "../legacy/frame_laminate_enthalpy.rs"]
mod frame_laminate_enthalpy;
#[path = "../legacy/free_surface_wall.rs"]
mod free_surface_wall;
#[path = "../legacy/incandescent.rs"]
mod incandescent;
#[path = "../legacy/interference_film_heating.rs"]
mod interference_film_heating;
#[path = "../legacy/ionized_wave_heating.rs"]
mod ionized_wave_heating;
#[path = "../legacy/laminate_harmonic_heat.rs"]
mod laminate_harmonic_heat;
#[path = "../legacy/laminate_thermal.rs"]
mod laminate_thermal;
#[path = "../legacy/laminate_thermal_dynamic.rs"]
mod laminate_thermal_dynamic;
#[path = "../legacy/laminate_thermal_dynamic_softening.rs"]
mod laminate_thermal_dynamic_softening;
#[path = "../legacy/laminate_thermoelastic.rs"]
mod laminate_thermoelastic;
#[path = "../legacy/laminate_thermoelastic_softening.rs"]
mod laminate_thermoelastic_softening;
#[path = "../legacy/layered_wave_heating.rs"]
mod layered_wave_heating;
#[path = "../legacy/layered_wave_photoelectric.rs"]
mod layered_wave_photoelectric;
#[path = "../legacy/liquid_transfer.rs"]
mod liquid_transfer;
#[path = "../legacy/material_immersed.rs"]
mod material_immersed;
#[path = "../legacy/material_immersed_ellipsoid.rs"]
mod material_immersed_ellipsoid;
#[path = "../legacy/material_immersed_settling.rs"]
mod material_immersed_settling;
#[path = "../legacy/membrane_thermal.rs"]
mod membrane_thermal;
#[path = "../legacy/moisture.rs"]
mod moisture;
#[path = "../legacy/molecular_heating.rs"]
mod molecular_heating;
#[path = "../legacy/molecular_shear.rs"]
mod molecular_shear;
#[path = "../legacy/moving_gas_boundary.rs"]
mod moving_gas_boundary;
#[path = "../legacy/phs_feedback_harmonics.rs"]
mod phs_feedback_harmonics;
#[path = "../legacy/phs_forced_branch.rs"]
mod phs_forced_branch;
#[path = "../legacy/phs_forced_feedback_harmonics.rs"]
mod phs_forced_feedback_harmonics;
#[path = "../legacy/phs_forced_frequency.rs"]
mod phs_forced_frequency;
#[path = "../legacy/phs_forced_parameter.rs"]
mod phs_forced_parameter;
#[path = "../legacy/phs_forced_resonance.rs"]
mod phs_forced_resonance;
#[path = "../legacy/phs_harmonic_impedance.rs"]
mod phs_harmonic_impedance;
#[path = "../legacy/phs_impedance_sideband.rs"]
mod phs_impedance_sideband;
#[path = "../legacy/phs_power_resonance.rs"]
mod phs_power_resonance;
#[path = "../legacy/phs_rational_boundary.rs"]
mod phs_rational_boundary;
#[path = "../legacy/phs_rational_sideband.rs"]
mod phs_rational_sideband;
#[path = "../legacy/phs_sideband.rs"]
mod phs_sideband;
#[path = "../legacy/phs_variational_feedback.rs"]
mod phs_variational_feedback;
#[path = "../legacy/phs_variational_shooting.rs"]
mod phs_variational_shooting;
#[path = "../legacy/planar_induction.rs"]
mod planar_induction;
#[path = "../legacy/plate_impact.rs"]
mod plate_impact;
#[path = "../legacy/plate_sustained.rs"]
mod plate_sustained;
#[path = "../legacy/porous_coherent_heating.rs"]
mod porous_coherent_heating;
#[path = "../legacy/porous_feedback_covariance.rs"]
mod porous_feedback_covariance;
#[path = "../legacy/porous_feedback_spectrum.rs"]
mod porous_feedback_spectrum;
#[path = "../legacy/porous_heating.rs"]
mod porous_heating;
#[path = "../legacy/porous_heating_feedback.rs"]
mod porous_heating_feedback;
#[path = "../legacy/porous_momentum.rs"]
mod porous_momentum;
#[path = "../legacy/porous_oblique_heating.rs"]
mod porous_oblique_heating;
#[path = "../legacy/porous_rotor.rs"]
mod porous_rotor;
#[path = "../legacy/port_spectrum.rs"]
mod port_spectrum;
#[path = "../legacy/preloaded_harmonics.rs"]
mod preloaded_harmonics;
#[path = "../legacy/reactive_liquid_gas.rs"]
mod reactive_liquid_gas;
#[path = "../legacy/rigid_caloric_contact.rs"]
mod rigid_caloric_contact;
#[path = "../legacy/rigid_caloric_network.rs"]
mod rigid_caloric_network;
#[path = "../legacy/rigid_damping_heat.rs"]
mod rigid_damping_heat;
#[path = "../legacy/rigid_liquid_release.rs"]
mod rigid_liquid_release;
#[path = "../legacy/rod_axial_relaxation.rs"]
mod rod_axial_relaxation;
#[path = "../legacy/rod_motion.rs"]
mod rod_motion;
#[path = "../legacy/rod_motion_fatigue.rs"]
mod rod_motion_fatigue;
#[path = "../legacy/scenario_magnetic.rs"]
mod scenario_magnetic;
#[path = "../legacy/scenario_open_boundary.rs"]
mod scenario_open_boundary;
#[path = "../legacy/scenario_pressure.rs"]
mod scenario_pressure;
#[path = "../legacy/scenario_sensor.rs"]
mod scenario_sensor;
#[path = "../legacy/scenario_velocity.rs"]
mod scenario_velocity;
#[path = "../legacy/scenario_wall_velocity.rs"]
mod scenario_wall_velocity;
#[path = "../legacy/solid_plastic_enthalpy.rs"]
mod solid_plastic_enthalpy;
#[path = "../legacy/solid_rational.rs"]
mod solid_rational;
#[path = "../legacy/spatial_induction_vibration.rs"]
mod spatial_induction_vibration;
#[path = "../legacy/strip_enthalpy.rs"]
mod strip_enthalpy;
#[path = "../legacy/strip_enthalpy_growth.rs"]
mod strip_enthalpy_growth;
#[path = "../legacy/strip_material_transport.rs"]
mod strip_material_transport;
#[path = "../legacy/sublimating_solid_gas.rs"]
mod sublimating_solid_gas;
#[path = "../legacy/thermovisco_dynamics.rs"]
mod thermovisco_dynamics;
#[path = "../legacy/tribothermal.rs"]
mod tribothermal;
#[path = "../legacy/visco_membrane_thermal.rs"]
mod visco_membrane_thermal;
