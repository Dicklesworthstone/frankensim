//! Shared conservative thermal transport, independent of any spatial solver.
//!
//! The enthalpy timeline owns delivered mass, thermal storage, contact exchange,
//! source work, event order and cancellation. Material crates implement its
//! [`enthalpy::ThermalLaw`] using their existing constitutive charts. Electrical,
//! mechanical and FEM consumers consequently share the SAME history and types,
//! without depending on each other's discretizations or constitutive models.
//!
//! This is the existing reduced, fixed-geometry control-volume model, not a
//! continuum FEM solve, an equation of state, or a melt-flow model. Its original
//! cell-uniformity, timestep and supplied-conductance assumptions still apply.

/// Resolved dry/wet counterflow heat and mass transfer with caller-owned properties.
pub mod wet_coil;

/// Multi-layer 1-D building-envelope heat conduction driven directly by
/// compiled `fs-matdb::NormalizedPack` material cards.
pub mod building_envelope;
/// Sourced PCB / conductor / adhesive / solder electrothermal assembly solver (A08).
pub mod pcb_electrothermal;
/// Sourced SAC305 / Sn63Pb37 solder phase-change caloric law and bounded creep integrator (A02).
pub mod solder_phase_creep;
/// The explicit enthalpy timeline behind the composition-kernel contract.
pub mod component;
/// Canonical scalar diffusion operator for heat, moisture, species and charge,
/// with its conservative finite-cell discretisation.
pub mod diffusion;
/// Thermal-domain solver lanes: primary-enthalpy Stefan phase change, lumped RC
/// port-thermodynamic networks, nonlinear T^4 gray-diffuse radiosity enclosures,
/// Parker laser-flash diffusivity recovery, and PO-2 loss-ownership intake.
pub mod domain;
pub mod enthalpy;
/// Universal thermal/fluid interface, hysteretic safety-interlock, and electrical/gas utility Components.
pub mod facility;
pub mod observers;
/// Mass-owned layer/cylinder/sphere fronts and thermostatted extinction.
pub mod phase_geometry;
/// Conservative solid/vapor exchange and implicit latent-energy feedback.
pub mod sublimation;
/// Continuum gas-film evaporation, condensation and original-chart latent cooling.
pub mod evaporation;
/// Finite-rate crystal history with original-branch latent-energy feedback.
pub mod crystallization;
/// Finite-lifetime excitation storage, radiative branching and nonradiative heat.
pub mod luminescence;

/// Compatibility path for the original conduction-owned timeline. This is a
/// re-export, not a second implementation or a conversion between state types.
pub mod transient {
    pub use crate::enthalpy as deposition;
}
