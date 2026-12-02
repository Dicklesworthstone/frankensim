//! # fs-vfit — passive rational approximation of frequency responses
//!
//! The bridge between offline frequency-domain results (BEM radiation
//! loads, TMM bore impedances, coupled-body mobilities) and
//! runtime-realizable filters: identify a compact stable pole-residue
//! model from tabulated `H(i*omega)` samples, CERTIFY passivity (grid +
//! Hamiltonian eigenvalue test) with convex repair when the raw
//! fit is active, and discretize by prewarped bilinear transform to
//! state-space and biquad-cascade forms.
//!
//! Two independent identification front ends — relaxed vector fitting
//! ([`vf`]) and the Loewner matrix pencil ([`loewner`]) — catch each
//! other's artifacts; the cross-check is part of the conformance
//! battery, not an afterthought.
//!
//! Sign conventions: everything is phrased on the Laplace axis
//! `s = i*omega` (equivalently `e^{+i*omega*t}` time dependence) with
//! real impulse responses enforced by conjugate-closed storage
//! ([`model::PoleTerm`]). Passivity is impedance-form positive
//! realness `Re H(i*omega) >= 0`.
//! Signed observation transfers use [`vector_fit_transfer`] without the
//! impedance direct-term sign bounds; that entry infers no passivity.
//!
//! LOAD-BEARING for acoustics consumers: FrankenSim's acoustics stack
//! (fs-duct, fs-bem, ...) uses the `e^{-i*omega*t}` convention, the
//! COMPLEX CONJUGATE of this crate's. Conjugate such data
//! (`H.conj()`) before fitting — otherwise the phase rotates the
//! wrong way through every resonance and no stable rational model can
//! fit it (an executed failure, pinned by the clarinet casebook).
//! `|H|` and `Re H` — the cents- and passivity-bearing quantities —
//! are conjugation-invariant.

/// Dispersion-relation causality tests of sampled responses before fitting.
pub mod causality;
pub mod discretize;
/// Reactive characteristic loads with physical storage and resistive loss.
pub mod impedance;
/// Same-sample passive quadratic pressure drops, composed with physical loads.
pub mod quadratic_loss;
pub mod loewner;
/// Multiport impedances with shared poles: fit, realization, passivity.
pub mod mimo;
pub mod model;
/// One-way, data-only acoustic observation FIRs; no passivity constraint.
pub mod observation;
pub mod passivity;
/// Passive frequency-dependent boundary loss with retained relaxation histories.
pub mod relaxation;
/// Same-sample FIR reflection and history-preserving implicit boundary menus.
pub mod scattering;
pub mod vf;
/// Passive integer-delay propagation with explicit wave storage.
pub mod waveguide;

pub use model::{PoleTerm, RationalModel, StateSpace};
pub use vf::{
    FitOptions, FitOutcome, FitReport, VfError, WeightPreset, vector_fit, vector_fit_transfer,
};

/// Bit-semantics surface version for `fs-vfit`'s fit + discretize +
/// filter-step pipeline (`golden-couplings.json` surface
/// `fs-vfit:fit-filter-bits`).
///
/// Version 1: initial cross-ISA golden freeze (`0xd00d_69e2_b740_e56b`,
/// 2026-08-23, bead `frankensim-music-v8-root-3ez8g.13.4`) under single-FMA
/// `fs_math::c64::C64::mul`.
/// Version 2: Kahan compensated `C64::mul` (`cdad81deeb`, `sum_products`,
/// Jeannerod Algorithm A3) in `fs-math` (`0x729d_a3b9_b427_503c`, bead
/// `frankensim-hb7ui`).
pub const VFIT_BIT_SEMANTICS_VERSION: u32 = 2;
