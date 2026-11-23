//! Frontier `[F]` 3D time-harmonic vector curl-curl Maxwell solver on H(curl)
//! 1-forms (`KM3.2`, feature-gated behind `cavity-3d`).
//!
//! Solves the full 3D vector wave equation
//! `curl(mu_r^-1 curl E) - k_0^2 eps_r_tilde(x) E = -j omega mu_0 J_port`
//! inside metallic microwave cavities with:
//! - True H(curl) Whitney/Nedelec 1-forms (orders `r = 1..=3`) built directly
//!   on `fs_feec::highorder::quad1d`, preserving the exact discrete de Rham
//!   property `curl(grad phi) = 0` so zero spurious zero-frequency modes
//!   contaminate the spectrum.
//! - Perfect Electric Conductor (PEC) cavity walls (`n x E = 0`) and TE10
//!   rectangular waveguide feed port impedance boundary conditions.
//! - Exact complex-symmetric indefinite sparse solving via interleaved
//!   `fs_sparse::direct::SymbolicLdlt` (AMD + 1x1/2x2 pivoting) wrapped as a
//!   `FlexiblePreconditioner` inside `fs_solver::FgmresState::run_cancellable`
//!   over `fs_solver::RealEquivalentComplexOp`.
//! - Discrete turntable / mode-stirrer rotation averaging and content-addressed
//!   `BLAKE3(cavity_geom, food_geom, eps_bucket_hash)` field envelope caching.
//! - Quantitative 3D-vs-1D corner-focusing error bands confirming `KM3.1`'s
//!   `L_edge / D_p < 4.0` escalation boundary.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// BLAKE3 field-envelope cache, turntable rotation averaging, and corner-focusing bands.
pub mod analysis;
/// Zero-new-dependency pure safe-Rust BLAKE3-256 content hasher.
pub mod blake3;
/// Structured 3D hexahedral H(curl) Nedelec 1-form complex and sparse assembly.
pub mod mesh;
/// Complex-symmetric indefinite Maxwell solver and empty-PEC modal eigensolver.
pub mod solver;

pub use analysis::{
    CavityFieldEnvelope, CornerFocusingBandConfig, CornerFocusingBandReport, CornerFocusingSample,
    EpsBucketSpec, FieldEnvelopeCache, FieldEnvelopeKey, FoodOccupancyBox,
    HeatingUniformityMetrics, TurntableAveragedResult, TurntableConfig, compute_heating_uniformity,
    exact_1d_pec_backed_slab_mean_q, extract_corner_focusing_refusal_bands, penetration_depth_m,
    run_turntable_averaged_heating,
};
pub use blake3::{Blake3Digest, Blake3Hasher, blake3_hash};
pub use mesh::{
    CavityBoxSpec, CavityError, CavityMesh3d, CellDielectric, EPS_0_F_PER_M, MAX_ELEMENT_ORDER,
    MAX_FREE_DOFS_3D, MICROWAVE_915_MHZ_HZ, MICROWAVE_2450_MHZ_HZ, MIN_EDGE_TO_PENETRATION_RATIO,
    MU_0_H_PER_M, SPEED_OF_LIGHT_M_PER_S, WaveguidePortSpec, WaveguidePortWall,
};
pub use solver::{
    AnalyticalCavityMode, CavityEigenConfig, CavityEigenSpectrum, CavityFieldSolution,
    CavitySolveConfig, analytical_pec_box_modes, compute_empty_pec_eigenmodes,
    solve_time_harmonic_cavity,
};
