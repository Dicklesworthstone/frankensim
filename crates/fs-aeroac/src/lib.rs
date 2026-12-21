//! # fs-aeroac — low-Mach aeroacoustic source models
//!
//! Bead frankensim-fsim-aeroacoustic-sources-9ok02 (IN PROGRESS —
//! this crate is the first slice): the acoustic-analogy half of the
//! honest hybrid. fs-lbm computes incompressible unsteady base flows
//! (its honest contract: NO acoustic radiation); this crate turns
//! extracted source terms into radiated spectra via Curle's analogy
//! in the FREQUENCY domain, where the 2D free-space Green's function
//! is the outgoing Hankel function — no time-tail convolution, no
//! 3D-formula-over-2D-data trap.
//!
//! The incompressible-flow analogy families provide RELATIVE spectral shapes
//! and scaling laws — see [`SCOPE_STATEMENT`]. The distinct [`monopole`] owner
//! observes an explicitly supplied three-dimensional physical volume source in
//! pascals, under its own compact-source and linear-propagation limits; it does
//! not promote the flow-derived spectra into calibrated SPL predictions.
//! The separate [`curle3d`] owner accepts prescribed 3D SI forces and retains
//! the same distinction between an acoustic transfer and source validation.
//! [`curle3d::quadrupole`] additionally propagates symmetric Lighthill volume
//! stresses, including their trace, with coherent pressure and vector velocity.
//!
//! Modules:
//! - [`bessel`]: self-contained deterministic J0/J1/Y0/Y1 and the
//!   outgoing Hankel functions, built exclusively from `fs_math::det`
//!   primitives (series with double-double accumulation below the
//!   crossover, programmatically generated asymptotic sums above it —
//!   NO transcribed coefficient tables to mis-copy), certified by the
//!   exact Wronskian identity and a cross-implementation oracle.
//! - [`curle2d`]: 2D frequency-domain Curle dipole radiation
//!   (e^{-i omega t} convention, matching the workspace acoustics
//!   doctrine).
//! - [`curle3d`]: free-space radiation of prescribed compact 3D forces [N] and
//!   volume sources [m³/s], with retarded-time and prepared harmonic operators.
//!   Coherent pressure/velocity and explicit source-coherence statistics retain
//!   interference, near-field motion and active/reactive intensity. These SI
//!   operators do not promote 2D data or validate source levels.
//! - [`bickley`]: Rayleigh-equation instability oracle for the
//!   Bickley jet `U = sech^2(y)` — the analytic reference the fs-lbm
//!   jet runs are validated against. Its own pins are SELF-VERIFIED
//!   exact eigenmodes (machine-zero ODE residuals re-proven per run).
//! - [`forced_jet`]: the causal forced response of a planar Bickley jet
//!   to the acoustic transverse velocity at a flue exit (beads
//!   pexfp.135/.138/.321): the linearised viscous vorticity dynamics
//!   integrated in time from a Kutta exit, giving one step response and
//!   its audio-rate hat weights from mouth velocity to labium
//!   displacement.
//! - [`regime`]: recorded 2D CentralMoment tonal-lock landscape (bead
//!   l011o), the inverse-cascade refusal to catalog those spectra as
//!   broadband flute noise, a spectral-flatness measurement, and a
//!   D3Q19 operator smoke that does not mint a 3D broadband table.
//! - [`slot_jet_3d`]: the 3-D slot-jet rig on the D3Q19
//!   central-moment operator (bead frankensim-music-v8-root-3ez8g.10.1)
//!   — the executed follow-up lane to the recorded 2-D tonal lock,
//!   with its own discipline laws and honest both-outcomes framing.
//! - [`jetcard`]: minted jet cards (bead
//!   frankensim-music-v8-root-3ez8g.10.2) — the typed boundary
//!   object between this lab lane and the audio-rate performance
//!   lane; the tonal interim card, the broadband card, and the
//!   honest refusal-boundary card, under the "no card -> refuse"
//!   menu law and the X-Struct-needs-a-residual authority rule.

/// Deterministic stereo WAV codec, true-peak metering, stem mixing, and audio artifact manifests.
pub mod audio_artifact;
pub mod bessel;
pub mod bickley;
pub mod curle2d;
pub mod curle3d;
/// Full-wave ideal half-plane diffraction with coherent pressure and velocity.
pub mod diffraction;
pub mod forced_jet;
/// Bounded windowed-sinc fractional-delay reconstruction on a source emission clock.
pub mod fractional_delay;
/// Generic real-time slot-channel, spatial Bickley jet, and sharp-edge aeroacoustic exciter.
pub mod jet_edge;
/// Generic turbulent jet/slot broadband aeroacoustic noise source.
pub mod jet_noise;
pub mod jetcard;
pub mod jetlab;
pub mod material;
/// Transverse and axial loads from linear unsteady viscous flow.
pub mod cylinder_flow;
/// Deterministic time-domain modal audio stem synthesizer.
pub mod modal_synthesis;
/// Causal three-dimensional radiation from physical compact volume sources.
pub mod monopole;
pub mod noisetable;
pub mod observation;
/// Pressure and flux through a moving porous surface.
pub mod panel_load;
pub mod regime;
/// Bounded scalar retarded-time emission and reception-window clocks.
pub mod retarded_clock;
/// Generic 3D image-source and reverberation room acoustics model.
pub mod room;
pub mod slot_jet_3d;
/// Deterministic 3D offline stereo spatializer (delay, Doppler/retarded tracks, directivity, room IR).
pub mod spatial_audio;

/// The honest-scope statement the two-dimensional flow-derived artifacts embed (the
/// bead's marketing-mutation guard asserts its presence): 2D line
/// sources radiate with cylindrical spreading and the analogy here is
/// a SHAPE and SCALING authority only.
pub const SCOPE_STATEMENT: &str = "fs-aeroac outputs are relative spectral shapes and scaling laws \
from a 2D incompressible base flow via Curle's analogy; they are NOT absolute SPL predictions. \
2D line-source (cylindrical-spreading) results additionally need a 2D-to-3D span correction \
before any comparison to measured levels.";

/// Typed refusal.
#[derive(Debug, Clone, PartialEq)]
pub enum AeroacError {
    /// A caller's explicit cancellation gate refused further observation work.
    Cancelled {
        /// Which operation stopped without publishing a partial result.
        what: &'static str,
    },
    /// The shared numerical harmonic fitter refused its input, budget or
    /// conditioning. Its diagnostics remain distinct from acoustic admission.
    HarmonicFit(fs_fft::harmonic::HarmonicFitError),
    /// The original exact-length transform refused its storage, buffers or data.
    Fft(fs_fft::GeneralFftError),
    /// Joint recorded-source estimation retained its original typed refusal.
    Welch(fs_fft::welch::WelchError),
    /// Non-finite input.
    NonFinite {
        /// Where.
        what: &'static str,
    },
    /// Physically invalid parameter (non-positive wavenumber, zero
    /// radius, empty grid...).
    InvalidParameter {
        /// What.
        what: &'static str,
    },
    /// An iterative solve did not converge; the partial state is
    /// refused, not returned.
    NotConverged {
        /// Which solve.
        what: &'static str,
        /// Final residual magnitude.
        residual: f64,
    },
}

impl core::fmt::Display for AeroacError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            AeroacError::Cancelled { what } => write!(f, "cancelled: {what}"),
            AeroacError::HarmonicFit(error) => write!(f, "force harmonic fit: {error}"),
            AeroacError::Fft(error) => write!(f, "force spectrum: {error}"),
            AeroacError::Welch(error) => write!(f, "recorded source spectrum: {error}"),
            AeroacError::NonFinite { what } => write!(f, "non-finite input: {what}"),
            AeroacError::InvalidParameter { what } => write!(f, "invalid parameter: {what}"),
            AeroacError::NotConverged { what, residual } => {
                write!(f, "not converged: {what} (residual {residual:e})")
            }
        }
    }
}

impl std::error::Error for AeroacError {}
