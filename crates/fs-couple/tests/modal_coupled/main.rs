//! Consolidated `fs-couple` `modal_coupled` integration tests (bead 3gc12.10.2).

// Re-exported for `material_gas_walls` which includes `src/gas_field_input/wall/tests.rs`.
pub(crate) use fs_couple::{dg_port, pcm_wav, render};

#[path = "../coupled_coefficient_update.rs"]
mod coupled_coefficient_update;
#[path = "../coupled_damping_update.rs"]
mod coupled_damping_update;
#[path = "../coupled_gap_motion.rs"]
mod coupled_gap_motion;
#[path = "../coupled_impulse.rs"]
mod coupled_impulse;
#[path = "../coupled_render.rs"]
mod coupled_render;
#[path = "../harmonic_pressure.rs"]
mod harmonic_pressure;
#[path = "../harmonic_pressure_frames.rs"]
mod harmonic_pressure_frames;
#[path = "../linear_impact.rs"]
mod linear_impact;
#[path = "../material_arms.rs"]
mod material_arms;
#[path = "../material_bridge.rs"]
mod material_bridge;
#[path = "../material_capacitor_motion.rs"]
mod material_capacitor_motion;
#[path = "../material_circuit.rs"]
mod material_circuit;
#[path = "../material_circuit_capacitance.rs"]
mod material_circuit_capacitance;
#[path = "../material_circuit_capacitance_block_rebind.rs"]
mod material_circuit_capacitance_block_rebind;
#[path = "../material_circuit_capacitance_blocks.rs"]
mod material_circuit_capacitance_blocks;
#[path = "../material_circuit_conductivity.rs"]
mod material_circuit_conductivity;
#[path = "../material_circuit_contacts.rs"]
mod material_circuit_contacts;
#[path = "../material_circuit_inductance.rs"]
mod material_circuit_inductance;
#[path = "../material_circuit_surface.rs"]
mod material_circuit_surface;
#[path = "../material_dielectric_capacitance.rs"]
mod material_dielectric_capacitance;
#[path = "../material_exchange_network.rs"]
mod material_exchange_network;
#[path = "../material_field_storage.rs"]
mod material_field_storage;
#[path = "../material_field_support.rs"]
mod material_field_support;
#[path = "../material_film_heat.rs"]
mod material_film_heat;
#[path = "../material_gas_walls.rs"]
mod material_gas_walls;
#[path = "../material_heat_network.rs"]
mod material_heat_network;
#[path = "../material_implicit_contact.rs"]
mod material_implicit_contact;
#[path = "../material_inductor_motion.rs"]
mod material_inductor_motion;
#[path = "../material_ingress.rs"]
mod material_ingress;
#[path = "../material_latent_conduction.rs"]
mod material_latent_conduction;
#[path = "../material_magnetic_coupling.rs"]
mod material_magnetic_coupling;
#[path = "../material_mechanical_acoustics.rs"]
mod material_mechanical_acoustics;
#[path = "../material_modal_valve.rs"]
mod material_modal_valve;
#[path = "../material_relaxation_heat.rs"]
mod material_relaxation_heat;
#[path = "../material_source_consumers.rs"]
mod material_source_consumers;
#[path = "../material_supported_strings.rs"]
mod material_supported_strings;
#[path = "../modal_articulated_impacts.rs"]
mod modal_articulated_impacts;
#[path = "../modal_contact.rs"]
mod modal_contact;
#[path = "../modal_contact_coulomb.rs"]
mod modal_contact_coulomb;
#[path = "../modal_contact_friction.rs"]
mod modal_contact_friction;
#[path = "../modal_contact_preload.rs"]
mod modal_contact_preload;
#[path = "../modal_coupling.rs"]
mod modal_coupling;
#[path = "../modal_free_mass.rs"]
mod modal_free_mass;
#[path = "../modal_impact.rs"]
mod modal_impact;
#[path = "../modal_impacts.rs"]
mod modal_impacts;
#[path = "../modal_material_composition.rs"]
mod modal_material_composition;
#[path = "../modal_multi_contact.rs"]
mod modal_multi_contact;
#[path = "../modal_multi_tangential.rs"]
mod modal_multi_tangential;
#[path = "../modal_planar_tangential.rs"]
mod modal_planar_tangential;
#[path = "../modal_rigid_impacts.rs"]
mod modal_rigid_impacts;
#[path = "../modal_slit_closure.rs"]
mod modal_slit_closure;
#[path = "../modal_tangential.rs"]
mod modal_tangential;
#[path = "../modal_workspace.rs"]
mod modal_workspace;
#[path = "../modalid_qp.rs"]
mod modalid_qp;
#[path = "../nonlinear_eddy_enthalpy.rs"]
mod nonlinear_eddy_enthalpy;
#[path = "../nonlinear_plate_basis.rs"]
mod nonlinear_plate_basis;
#[path = "../nonlinear_plate_damping.rs"]
mod nonlinear_plate_damping;
#[path = "../nonlinear_plate_radiation.rs"]
mod nonlinear_plate_radiation;
#[path = "../nonlinear_plate_relaxation.rs"]
mod nonlinear_plate_relaxation;
#[path = "../port_identity.rs"]
mod port_identity;
#[path = "../port_schema_adoption.rs"]
mod port_schema_adoption;
#[path = "../spatial_solid_enthalpy.rs"]
mod spatial_solid_enthalpy;
