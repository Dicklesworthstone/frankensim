//! Material-resolved electromagnetic field problems on the shared numerical owners.
//!
//! The first rung is linear, isotropic, fixed-state planar magnetostatics:
//! -div(mu^-1 grad(A_z)) = J_z, B = (d_y A_z, -d_x A_z), H = B/mu.
//! The mesh, weighted Hodge, sparse assembly and checked Krylov recurrence remain
//! owned by fs-rep-mesh, fs-feec, fs-sparse and fs-solver. Material admission is
//! shared with the existing source-derived circuit inductance.
//! Explicit permanent-magnet cells add source-backed reversible recoil
//! B=mu_recoil H+Br with specimen orientation and checked operating limits.
//! Their exact weak source terms reuse this field solve and sampling path;
//! stored energy uses the declared fixed-remanence reference.
//!
//! Distributed signed unit-current profiles extract reciprocal self/mutual
//! inductance from the actual field/material geometry. The full magnetic
//! storage block drives the existing Kirchhoff circuit DAE, with explicit
//! end/leakage data and circuit-state field reconstruction in the same frame.
//! Fixed-remanence windings additionally retain their zero-current field and
//! total-flux offset. Native circuit coordinates remain incremental linkage;
//! actual reconstructed fields and accepted Ohmic/circuit endpoints must stay
//! within every original recoil envelope.
//!
//! Explicit geometry/frame correspondence transfers the computed field into
//! existing moving-conductor/current/heat/flow owners. That coupling is one-way
//! in the low-induction regime: their induced currents do not update this field.
//! `planar::eddy` additionally retains stationary planar induction history and
//! spatial Ohmic heat, including floating conductor current-return constraints.
//! Both linear midpoint and nonlinear backward-Euler induction include fixed
//! oriented recoil sources and preserve their original operating envelopes.
//! `planar::eddy::moving` adds prescribed Eulerian conductor velocity, spatial
//! induction feedback and consistent Joule/Lorentz work on the same fixed mesh.
//! `planar::eddy::nonlinear::moving` extends that motion to source-bound H(B)
//! and fixed-recoil bias, with nonsymmetric Newton/FGMRES and separate positive
//! backward-Euler numerical loss. It retains fixed material occupancy and axes.
//! There is no hysteresis, irreversible demagnetization, moving-geometry
//! induction or distributed magnetostriction claim.
//! `planar::nonlinear` combines source-bound reversible H(B), linear media and
//! oriented recoil magnets in the same mesh, with source-integrated energy,
//! checked operating limits and the same Hodge, gauge and transfer owners.
//! Its nonlinear fields can drive existing imposed-field flow consumers; they
//! do not acquire the linear winding/induction superposition assumptions.
//! `planar::eddy::nonlinear` evolves those same H(B) fields with the original
//! floating-conductor projection and spatial Joule heating. Its backward-Euler
//! numerical dissipation is explicit and is never relabeled as material heat.
//! [`force`] transfers a static field's closed exterior Maxwell-stress integral
//! to the existing mechanical wrench owner, including admitted enclosed recoil
//! magnets. Its contour remains in an induced-linear exterior medium; it does
//! not evolve geometry. Static linear and reversible nonlinear planar fields
//! also expose native virtual work at held integrated currents and boundary
//! A_z, using the actual discrete magnetic potential and nonlinear coenergy.
//! An explicit rigid-magnet mode carries recoil directions with the material
//! frame and extracts permanent-magnet torque from the original field.
//! The dielectric field uses the same contour integral for electric force and
//! torque. Native circuit electrode potentials can reconstruct its original
//! spatial field and mechanical load without another field solve.
//! [`spatial::electrostatic`] uses the shared tetrahedral operators for full
//! three-dimensional dielectric fields, volume charge and exterior displacement
//! traces. Scalar and oriented principal permittivities retain their original
//! material sources. Its charge-checked capacitance feeds the same native
//! circuit owner, and its exterior Maxwell stress supplies mechanical wrenches.
//! [`spatial::vector_potential::induction::terminals`] drives actual 3D
//! conducting regions through physical electrodes, preserving native induction,
//! charge continuity, local heat, Lorentz loads and terminal electrical work.

/// Frontier `[F]` 3D time-harmonic vector curl-curl Maxwell cavity solver on H(curl) 1-forms.
#[cfg(feature = "cavity-3d")]
pub mod cavity;
/// Spatial source-bound DC current, Joule heat and geometry-derived resistance.
pub mod conduction;
/// Executable `fs_ports::Component` adapter for 1D microwave/RF dielectric heating.
#[cfg(feature = "component")]
pub mod dielectric_component;
/// Spatial source-bound dielectric fields and geometry-derived capacitance.
pub mod electrostatic;
pub mod force;
/// Regime-bounded core-loss post-processing maps (Steinmetz / Bertotti) and non-double-counting
/// electromagnetic-to-thermal loss ownership ledgers (`LossOwnershipReceipt`, PO-2).
pub mod loss;
/// Rotating electric machines: 2D FEEC switched reluctance, quasi-3D multi-slice
/// axial-flux permanent magnet, and wound-field synchronous Component adapters.
pub mod machines;
/// Source-pack bridges for electrical-steel B-H curves, regime-bounded core-loss
/// equations, permanent-magnet temperature/recoil admission, and explicit
/// cross-product non-transfer guards (`frankensim-7sga6.1.12`).
#[cfg(feature = "component")]
pub mod magnetic_packs;
/// Moving-conductor MQS regime monitors (A-002), PO-13 three-way power closure exports,
/// ALE vs co-moving frame agreement, 2.5-D multislice + skew escalation ladder, and
/// analytical moving-slab / induction-rotor / Dowell skin-proximity oracles.
pub mod moving_conductor;
/// Equivariant circular electromagnetic sliding interface (P1 mortar & Fourier airgap lanes,
/// disjoint PO-9 compatibility/conservation receipts, A-005 Bloch sector admission, airgap torque).
pub mod sliding_interface;
/// Executable `fs_ports::Component` adapter for 2D planar induction heating coils.
#[cfg(feature = "component")]
pub mod induction_component;
pub mod planar;
/// Power balance of a microwave oven's mixed cavity: food, walls and feed.
#[cfg(feature = "component")]
pub mod reverberant_oven;
/// Source-bound planar dielectric scattering and coherent vector beam diffraction.
/// Separate from the mesh magnetoquasistatic field owners.
#[cfg(feature = "plane-wave")]
pub mod plane_wave;
/// Three-dimensional magnetic, Ohmic and dielectric fields on shared tetrahedra.
pub mod spatial;
pub mod transfer;
pub mod winding;

mod scalar_potential;
