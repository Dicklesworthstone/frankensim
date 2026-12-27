//! 1D viscothermal duct/horn acoustics
//! (bead frankensim-fsim-duct-acoustics-zdmm1, musical-acoustics
//! program): transfer matrices over cylinder and cone segments with
//! Zwikker–Kosten wide-tube losses, low-`ka` radiation loads, and
//! input impedance. A clarinet bore, a muffler, and an HVAC run are
//! the same object here — per the program doctrine there is no
//! instrument-specific code path, and every medium property is DERIVED
//! from an `fs_material::gas::GasState` (temperature, pressure, gas),
//! never hardcoded.
//!
//! TIME CONVENTION (pinned, matching `fs_bem::helmholtz`): fields vary
//! as `e^{-i omega t}`, travelling waves as `e^{i(kx - omega t)}`, so
//! attenuation requires `Im k > 0` and mass-like radiation reactance
//! is NEGATIVE imaginary. Both signs are pinned by executable tests
//! (passivity of `Re Z_in`, resonance flattening, decay), not trusted
//! from convention labels.
//!
//! PHYSICS — wide-tube (large shear number) Zwikker–Kosten first
//! order. With shear number `rv = r sqrt(rho omega / mu)` (the tube
//! radius over the viscous boundary-layer scale):
//!
//! `k  = k0 [1 + (1 + i)/(sqrt2 rv) (1 + (gamma - 1)/sqrt(Pr))]`
//! `Zc = (rho c / S) [1 + (1 + i)/(sqrt2 rv) (1 - (gamma - 1)/sqrt(Pr))]`
//!
//! equivalently `Im k = alpha = (1/(r c)) sqrt(nu omega / 2)
//! (1 + (gamma - 1)/sqrt(Pr))` — the classic Kirchhoff wall-loss
//! attenuation. Validity is a NAMED refusal, not degradation: below
//! [`MIN_SHEAR_NUMBER`] in either active diffusion layer the wide-tube
//! expansion is invalid. Large coupled thermal corrections also refuse.
//! Narrow tubes use [`LossModel::Bessel`],
//! which stores Helmholtz `k` (`e^{ikx}`), not telegraph `γ`.
//! A locally reacting wall is an optional
//! [`fs_phs::WallPin`] on [`input_impedance_wall`].
//!
//! TRANSFER MATRICES are never transcribed from a book: each segment's
//! 2-port `[p1, U1] = M [p2, U2]` is built NUMERICALLY from the two
//! exact analytic basis solutions of its 1D Helmholtz problem — plane
//! waves `e^{+-ikx}` for cylinders, spherical waves `e^{+-ikx}/x` for
//! cones — with the transmission-line relation
//! `U = S p' / (i k z_specific)` under the pinned convention (the
//! lossless limit reduces to `U = S p'/(i omega rho)`; the lossy form
//! is what lets the ZK impedance correction enter the propagation).
//! Transcription errors are structurally impossible; the oracles below
//! (closed-form cotangent, cylinder limit of the cone, composition
//! exactness, complete-cone harmonics) arbitrate the construction.
//!
//! RADIATION LOADS are the classic low-`ka` fits: unflanged
//! `Z = (rho c / S)[(ka)^2/4 - i 0.6133 ka]` (Levine–Schwinger) and
//! flanged `Z = (rho c / S)[(ka)^2/2 - i 0.8216 ka]`, refused above
//! [`MAX_RADIATION_KA`] by name. The Helmholtz-BEM facility is the
//! recorded successor for computed loads.
//!
//! Determinism: sequential fixed-order arithmetic through
//! `fs_math::det` and `fs_la::eigen_complex::lu_complex`; repeat
//! evaluations are bitwise identical.
//!
//! `LossModel::Bessel` is the frequency-by-frequency Zwikker–Kosten
//! wall law (`fs_phs::zwikker_kosten_f`). A tone-hole chimney is a
//! short cylinder plus a flanged mouth (Bessel when the bore
//! asked for WideTube, so a narrow neck does not refuse or
//! jump at `r_v = 10`).
//! Lossy cones cascade spherical substations at local radius
//! (lossless stays the exact one-shot `e^{±ikx}/x` 2-port).
//! Deferred: (none of the original list remains) — fingering tables
//! landed as [`FingeringTable`] (bead 3ez8g.6.1), BEM-computed
//! radiation loads are consumed by the tabulated-load lane (bead
//! zolja). The multimodal horn expansion LANDED as the
//! [`modal`] module (music bead 3ez8g.4.1) — its recorded trigger was
//! executed: a trumpet-like flare's plane-wave peaks miss the
//! multimodal structure by ~15 cents.

pub mod modal;
/// Shared analytic/tabulated mouth-load selection for acoustic consumers.
pub use modal::MouthLoad;
/// Stable wave/reflection and Redheffer composition with explicit conditioning.
pub mod compose;
/// Material-driven pressure waves and viscothermal losses for gases and liquids,
/// with shared geometry, wall response and stable pressure/volume-flow composition.
pub mod fluid;
/// Exact subsonic uniform-flow cylinder characteristics and physical disturbance power.
pub mod convected;
/// Finite porous layers with transmission, reflection and coherent absorption.
pub mod porous;
/// Smooth plane-wave profiles and declared integration/slice axes.
pub mod profile;
/// Harmonic molecular dispersion coupled to the original wall-diffusion law.
pub mod molecular;
pub use profile::{ConeSlices, RadiusProfile, RiccatiSteps};
/// Source-owned local wall response shared by constant and varying gas paths.
pub mod wall;
pub use wall::{WallLaw, WallModel};
/// Independently declared exterior gas at the bell and side-hole radiation ports.
pub mod exterior;
/// Generic frequency-domain duct graphs, loops and labelled N-port impedances.
pub mod network;
/// Reusable inverse transform of a duct's harmonic pressure or flow transfer.
pub mod reflectance;
/// Bracketed resonance and half-power bandwidth from original harmonic responses.
pub mod resonance;
/// Exact thin-wall unflanged radiation load below the axisymmetric cutoff.
pub mod levine_schwinger;
pub use levine_schwinger::{LsQuadrature, LsSolution, LS_MAX_KA, levine_schwinger_impedance};
/// A closed-open air column's plane-wave modes (the resonator-tube law of fs-couple's `bar_strike`, copied) and the
/// column alone as a composition-kernel Component.
pub mod closed_open;
/// Multimodal flanged circular-pipe radiation load, continuous in `ka`.
pub mod flanged;
pub use flanged::{FLANGED_MAX_KA, FLANGED_MAX_MODES, FLANGED_MODES, flanged_pipe_impedance,
    flanged_pipe_impedance_with_exterior};
/// Lossless variable-area plane-wave DG in the time domain (M2.2-W3a).
pub mod dg;
/// Generic time-domain staggered finite-volume viscothermal branched duct and
/// coherent retarded-time multi-aperture receiver.
pub mod live_duct;
/// Passive acoustic duct/horn termination impedance networks (cavity/baffle loads).
pub mod termination_networks;
/// Branching duct valve-port switching and cross-fading admittance models.
pub mod valve_port;
/// One-way diagnostic for periodically driven nonlinear pressure waves.
pub mod burgers;
/// Opt-in, finite-expansion Landau first/second sound and thermal counterflow.
#[cfg(feature = "superfluid")]
pub mod superfluid;
/// Source-owned finite-amplitude Euler propagation on existing duct geometry.
#[cfg(feature = "nonlinear-euler")]
pub mod nonlinear;
#[cfg(test)]
mod gas_admission_tests;
/// Tone holes whose chimney is a chain of duct sections (undercuts).
mod chimney;
pub use chimney::{
    PROFILED_CHIMNEY_LIMITATION, profiled_tone_hole_junction, profiled_tone_hole_shunt,
};
/// Equivalent lengths of a compact tone hole: the engine's and the printed thick-wall set. Public
/// so that fs-couple's lumped closed hole takes its printed closed-hole lengths from here.
pub mod hole_lengths;
/// Opt-in external radiation interaction between open tone holes and the bell (TMMI).
mod interaction;
pub use interaction::OpenHoleInteraction;

mod section_memo;
pub use section_memo::{section_memo, section_memo_counts};

use fs_la::eigen_complex::lu_complex;
use fs_material::fluid_acoustics::{FluidAcousticState, FluidAcoustics};
use fs_material::gas::GasState;
use fs_math::c64::C64;
use fs_math::det;
use fs_phs::{
    WallPin, side_hole_inner_length, side_hole_mutual_length, side_hole_series_length,
    wall_admittance_per_metre, zk_one_minus_f, zwikker_kosten_f,
};

/// Wide-tube validity floor: below this shear number the first-order
/// Zwikker–Kosten expansion is refused by name.
pub const MIN_SHEAR_NUMBER: f64 = 10.0;

/// Low-`ka` radiation-fit validity ceiling.
pub const MAX_RADIATION_KA: f64 = 1.0;

/// Bit semantics of the TMM response (`golden-couplings.json` surface
/// `fs-duct:tmm-bits`). Version 2: Bessel and wall-folded `Zc` are the
/// `e^{-iωt}` (conjugated) characteristic impedance, tied to `k`.
/// Version 3: `FlangedOpen` (bells and open tone holes) is the multimodal
/// flanged-pipe load ([`flanged_pipe_impedance`]) at every `ka`.
/// Version 4: homogeneous side-branch chimney scattering (`cec111c129`,
/// `tone_hole_scattering`) and direct bounded homogeneous cylinder
/// propagation (`3c332d3585`, `TwoPort::from_cylinder_wave` / `uniform_wave`),
/// both using `fs_math::det` arithmetic.
pub const TMM_BIT_SEMANTICS_VERSION: u32 = 4;

/// Typed refusals with stable `FS-DUCT-*` codes.
#[derive(Debug, Clone, PartialEq)]
pub enum DuctError {
    /// A smooth-profile step-boundary cancellation published no partial port.
    Cancelled { completed_steps: usize },
    /// The exact LS dominant-mode solution stops at the first axisymmetric cutoff.
    LevineSchwingerCutoff {
        /// Requested acoustic radius.
        ka: f64,
        /// First positive J1 root, computed by the shared modal owner.
        cutoff: f64,
    },
    /// A parameter is non-finite or out of range.
    BadParameter {
        /// Which parameter refused.
        what: &'static str,
    },
    /// The wide-tube loss model is invalid for this tube/frequency.
    TooNarrow {
        /// Measured shear number.
        shear_number: f64,
    },
    /// The radiation load of the refusing model is invalid at this frequency.
    RadiationKaTooLarge {
        /// Measured `ka` at the radiating mouth.
        ka: f64,
        /// The ceiling of the model that refused: [`MAX_RADIATION_KA`] for the unflanged low-`ka` fit, [`FLANGED_MAX_KA`] for the flanged load.
        ceiling: f64,
    },
    /// A tabulated load was queried outside its frequency support.
    OutOfTable {
        /// The refused query frequency [rad/s].
        omega: f64,
        /// Table lower bound [rad/s].
        omega_lo: f64,
        /// Table upper bound [rad/s].
        omega_hi: f64,
    },
    /// A time-domain propagator's eigen-residual or exponential-action certificate exceeded tolerance.
    PropagatorCertificate {
        /// Measured relative residual or error bound.
        residual: f64,
        /// Requested tolerance ceiling.
        tol: f64,
    },
    /// The duct has no segments.
    EmptyDuct,
    /// Singular local algebra or a declared composition condition bound exceeded.
    Singular,
    /// ISO 9613-1 was asked of a gas not admitted as terrestrial air; the
    /// refusal names the species.
    NonTerrestrialAir(fs_material::iso9613::Iso9613Refusal),
    /// A DG wall-diffusion law refused at one wall quadrature point. The
    /// owner's reason travels unchanged with the bore radius and axial
    /// position it refused at.
    WallDiffusionUnresolved {
        /// The fs-phs refusal, unchanged.
        reason: fs_phs::PhsError,
        /// Bore radius at the refusing point [m].
        radius_m: f64,
        /// Axial position of the refusing point [m].
        x_m: f64,
    },
    /// The source-positive molecular heat integral retained its original refusal.
    MolecularHeatUnresolved { reason: fs_phs::PhsError },
    /// The physical solid-wall source integral retained its original refusal.
    CompliantWallHeatUnresolved { reason: fs_phs::PhsError },
    /// The physical fluid-viscosity source integral retained its original refusal.
    ViscousHeatUnresolved { reason: fs_phs::PhsError },
    /// The original intrinsic porous viscous/thermal source integral refused.
    PorousHeatUnresolved { reason: fs_phs::PhsError },
}

impl core::fmt::Display for DuctError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DuctError::Cancelled { completed_steps } => write!(f,
                "FS-DUCT-CANCELLED: profile propagation stopped after {completed_steps} complete steps"),
            DuctError::LevineSchwingerCutoff { ka, cutoff } => write!(f,
                "FS-DUCT-LS-CUTOFF: ka = {ka:.12e} must be below first axisymmetric cutoff {cutoff:.12e}"),
            DuctError::BadParameter { what } => write!(f, "FS-DUCT-BAD-PARAMETER: {what}"),
            DuctError::TooNarrow { shear_number } => write!(
                f,
                "FS-DUCT-TOO-NARROW: shear number {shear_number:.2} below the wide-tube floor \
                 {MIN_SHEAR_NUMBER}"
            ),
            DuctError::RadiationKaTooLarge { ka, ceiling } => write!(
                f,
                "FS-DUCT-RADIATION-KA: ka = {ka:.3} beyond the ceiling {ceiling} of the radiation load that refused"
            ),
            DuctError::OutOfTable {
                omega,
                omega_lo,
                omega_hi,
            } => write!(
                f,
                "FS-DUCT-OUT-OF-TABLE: omega = {omega:.4e} outside the tabulated load support \
                 [{omega_lo:.4e}, {omega_hi:.4e}] (tables never extrapolate)"
            ),
            DuctError::PropagatorCertificate { residual, tol } => write!(
                f,
                "FS-DUCT-PROPAGATOR-CERTIFICATE: residual {residual:.4e} exceeds tolerance {tol:.4e}"
            ),
            DuctError::EmptyDuct => write!(f, "FS-DUCT-EMPTY: a duct needs at least one segment"),
            DuctError::Singular => write!(f, "FS-DUCT-SINGULAR: basis solve refused"),
            DuctError::NonTerrestrialAir(refusal) => write!(f, "FS-DUCT-NON-TERRESTRIAL-AIR: {refusal}"),
            DuctError::WallDiffusionUnresolved { reason, radius_m, x_m } => write!(f,
                "FS-DUCT-WALL-DIFFUSION: at x = {x_m:.6e} m, radius {radius_m:.6e} m: {reason}"),
            DuctError::MolecularHeatUnresolved { reason } => write!(f,
                "FS-DUCT-MOLECULAR-HEAT: {reason}"),
            DuctError::CompliantWallHeatUnresolved { reason } => write!(f,
                "FS-DUCT-COMPLIANT-WALL-HEAT: {reason}"),
            DuctError::ViscousHeatUnresolved { reason } => write!(f,
                "FS-DUCT-VISCOUS-HEAT: {reason}"),
            DuctError::PorousHeatUnresolved { reason } => write!(f,
                "FS-DUCT-POROUS-HEAT: {reason}"),
        }
    }
}

impl std::error::Error for DuctError {}

/// Axial loss model for a segment chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossModel {
    /// Ideal lossless propagation (`k` and `Zc` real) — the exact
    /// closed-form arm and the dropped-losses mutation baseline.
    Lossless,
    /// First-order wide-tube Zwikker–Kosten viscothermal losses.
    WideTube,
    /// Frequency-by-frequency Zwikker–Kosten: `F(r_v) = 2 J₁(ζ)/(ζ J₀(ζ))`
    /// at this `ω`, valid at every shear number. A cone still uses the
    /// spherical `e^{\pm ikx}/x` basis. This is not a Foster fit.
    Bessel,
}

/// Open/closed state of a tone hole, or a vent fraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HoleState {
    /// Hole open to the exterior through its chimney.
    Open,
    /// Hole sealed at the outer end (pad down): a closed cavity.
    Closed,
    /// Opening `σ ∈ (0, 1)`: `Y = σ Y_open + (1−σ) Y_closed`.
    Vent(f64),
}

fn hole_sigma(state: HoleState) -> f64 {
    match state {
        HoleState::Open => 1.0,
        HoleState::Closed => 0.0,
        HoleState::Vent(s) => s.clamp(0.0, 1.0),
    }
}

/// One duct segment. Lengths and radii in metres.
#[derive(Debug, Clone, PartialEq)]
pub enum Segment {
    /// Shared validated smooth radius data, with an explicit integration axis.
    Profile {
        profile: std::sync::Arc<RadiusProfile>,
        steps: RiccatiSteps,
    },
    /// Straight cylinder.
    Cylinder {
        /// Bore radius [m].
        radius: f64,
        /// Axial length [m].
        length: f64,
    },
    /// Truncated cone (linear radius taper; exact spherical-wave
    /// 1D propagation). Lossy cones cascade substations at local
    /// radius; lossless is the one-shot `e^{±ikx}/x` 2-port.
    Cone {
        /// Inlet radius [m].
        inlet_radius: f64,
        /// Outlet radius [m].
        outlet_radius: f64,
        /// Axial length [m].
        length: f64,
    },
    /// A tone hole: a zero-axial-length side branch at this point in
    /// the chain — compact T-junction `series(Z_s/2) · shunt(Z_h) ·
    /// series(Z_s/2)` with Nederveen `t_s = −0.37 b²/a` on an open
    /// hole (closed pads stay a pure shunt).
    /// OPEN: chimney mass with inner matching on `b/a` (Lefebvre and
    /// Scavone 2012 Eq. 13, from Dubos et al. 1999 Eq. 73; see
    /// `fs_phs::side_hole_inner_length`)
    /// plus wall-flanged `0.8216 b` and flanged radiation resistance.
    /// CLOSED: the chimney cavity's compliance.
    ToneHole {
        /// Hole (chimney) radius b [m]; must be smaller than the bore
        /// radius.
        hole_radius: f64,
        /// Chimney height h (wall thickness plus pad lift geometry)
        /// [m].
        chimney_height: f64,
        /// Main-bore radius at the hole [m].
        bore_radius: f64,
        /// Open or closed.
        state: HoleState,
    },
}

impl Segment {
    /// Admit primitive geometry without evaluating an acoustic solve.
    /// Assembly consumers share this same strict hole/bore and positivity law.
    pub fn validate(&self) -> Result<(), DuctError> {
        let ok = |v: f64| v > 0.0 && v.is_finite();
        let valid = match *self {
            Segment::Profile { steps, .. } => return steps.validate(),
            Segment::Cylinder { radius, length } => ok(radius) && ok(length),
            Segment::Cone {
                inlet_radius,
                outlet_radius,
                length,
            } => ok(inlet_radius) && ok(outlet_radius) && ok(length),
            Segment::ToneHole {
                hole_radius,
                chimney_height,
                bore_radius,
                ..
            } => {
                ok(hole_radius)
                    && ok(chimney_height)
                    && ok(bore_radius)
                    && hole_radius < bore_radius
            }
        };
        if valid {
            Ok(())
        } else {
            Err(DuctError::BadParameter {
                what: "segment radii and lengths must be positive and finite",
            })
        }
    }

    fn mean_radius(&self) -> f64 {
        match *self {
            Segment::Profile { ref profile, .. } => profile.eval(profile.length()/2.0),
            Segment::Cylinder { radius, .. } => radius,
            Segment::Cone {
                inlet_radius,
                outlet_radius,
                ..
            } => f64::midpoint(inlet_radius, outlet_radius),
            Segment::ToneHole { bore_radius, .. } => bore_radius,
        }
    }

    /// Radius at the segment's inlet plane, where an upstream source couples.
    #[must_use]
    pub fn inlet_radius(&self) -> f64 {
        match *self {
            Segment::Profile { ref profile, .. } => profile.inlet_radius(),
            Segment::Cylinder { radius, .. } => radius,
            Segment::Cone { inlet_radius, .. } => inlet_radius,
            Segment::ToneHole { bore_radius, .. } => bore_radius,
        }
    }

    /// Radius at the segment's outlet plane.
    #[must_use]
    pub fn outlet_radius(&self) -> f64 {
        match *self {
            Segment::Profile { ref profile, .. } => profile.outlet_radius(),
            Segment::Cylinder { radius, .. } => radius,
            Segment::Cone { outlet_radius, .. } => outlet_radius,
            Segment::ToneHole { bore_radius, .. } => bore_radius,
        }
    }

    /// Physical axial extent; a compact shunt adds no main-bore length.
    pub fn axial_length(&self) -> f64 {
        match *self {
            Segment::Profile { ref profile, .. } => profile.length(),
            Segment::Cylinder { length, .. } | Segment::Cone { length, .. } => length,
            Segment::ToneHole { .. } => 0.0,
        }
    }
}

/// Termination at the far (outlet) end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    /// Rigid closed end (`Z -> infinity`).
    Closed,
    /// Ideal pressure-release open end (`Z = 0`) — the textbook limit
    /// used by the closed-form oracles.
    IdealOpen,
    /// Unflanged-pipe low-`ka` radiation load (Levine–Schwinger fit,
    /// end correction 0.6133 a). Refuses above ka 1.
    UnflangedOpen,
    /// Exact thin-wall Levine-Schwinger WH load; numerical resolution is explicit.
    UnflangedThinWall {
        /// Fixed-node quadrature resolution for the original integrals.
        quadrature: levine_schwinger::LsQuadrature,
    },
    /// Multimodal flanged-pipe load ([`flanged_pipe_impedance`]), continuous up
    /// to [`FLANGED_MAX_KA`]; its end correction tends to 0.8216 a as ka -> 0.
    FlangedOpen,
}

/// A duct: an ordered chain of segments from input to termination.
#[derive(Debug, Clone, PartialEq)]
pub struct Duct {
    /// Segments, input first.
    pub segments: Vec<Segment>,
}

impl Duct {
    /// Build a cylindrical chain from inlet-first `(area_m2, length_m)` pairs.
    ///
    /// # Errors
    /// An empty chain, nonpositive or nonfinite dimensions, or an area too
    /// small to represent its squared radius.
    pub fn from_area_sections(sections: &[(f64, f64)]) -> Result<Self, DuctError> {
        if sections.is_empty() {
            return Err(DuctError::EmptyDuct);
        }
        let mut segments = Vec::with_capacity(sections.len());
        for &(area, length) in sections {
            let radius_sq = area / core::f64::consts::PI;
            if !(radius_sq.is_finite() && radius_sq > 0.0 && length.is_finite() && length > 0.0) {
                return Err(DuctError::BadParameter {
                    what: "area sections need a positive finite squared radius and length",
                });
            }
            segments.push(Segment::Cylinder {
                radius: det::sqrt(radius_sq),
                length,
            });
        }
        Ok(Self { segments })
    }
}

/// The complex wavenumber and characteristic impedance of a segment at
/// one frequency, with the validity diagnostic that admitted them.
#[derive(Debug, Clone, Copy)]
pub struct SegmentWave {
    /// Complex axial wavenumber `k` [1/m] (`Im k >= 0` is decay).
    pub wavenumber: C64,
    /// Plane-wave characteristic impedance `Zc = rho c / S` with the
    /// viscothermal correction [Pa s/m^3].
    pub characteristic_impedance: C64,
    /// Area-free specific impedance `rho c (1 + eps_z)` [Pa s/m] — the
    /// transmission-line series relation the basis solutions use
    /// (`U = S p' / (i k z_specific)`), so the ZK impedance correction
    /// (equivalently the complex effective density) actually enters
    /// the propagation instead of being a decorative field.
    pub specific_impedance: C64,
    /// Shear number `rv` that admitted the wide-tube model (infinite
    /// for the lossless arm).
    pub shear_number: f64,
}

// Resolve the component normal to a real transverse wavenumber in the
// original isotropic medium: q² = k² - k_t², exp(-i omega t). Form the
// dimensional difference BEFORE scaling: dividing k and k_t separately
// rounds away their small separation near cutoff. Scaling the factored
// real part avoids squaring dimensional wavenumbers; evaluating 2 Re(k) Im(k)
// directly also retains the weak phase of a strongly evanescent mode.
fn normal_wavenumber(k: C64, transverse: f64) -> C64 {
    if transverse == 0.0 {
        return k;
    }
    let scale = k.re.abs().max(k.im.abs()).max(transverse.abs());
    let re = k.re / scale;
    let im = k.im / scale;
    let difference = (k.re - transverse) / scale;
    let sum = re + transverse / scale;
    let squared = C64::new(difference.mul_add(sum, -(im * im)), 2.0 * re * im);
    let q = squared.sqrt().scale(scale);
    // Forward-decaying branch, including the real propagating limit.
    if q.im < 0.0 || (q.im == 0.0 && q.re < 0.0) {
        -q
    } else {
        q
    }
}

/// A solved input impedance with its validity diagnostics.
#[derive(Debug, Clone, Copy)]
pub struct DuctResponse {
    /// Angular frequency [rad/s].
    pub omega: f64,
    /// Input impedance `Z_in = p/U` at the inlet plane [Pa s/m^3].
    pub impedance: C64,
    /// Smallest shear number over the chain (the loss-model margin).
    pub min_shear_number: f64,
    /// `ka` at the radiating mouth (0 for closed/ideal terminations).
    pub mouth_ka: f64,
    /// Mouth volume-velocity over inlet volume-velocity from the ABCD
    /// chain and `Z_L`. Zero at a closed termination.
    pub u_mouth_over_u_in: C64,
    /// Mouth pressure over inlet volume-velocity (`Z_L U_mouth / U_in`).
    /// Zero at a closed termination.
    pub p_mouth_over_u_in: C64,
    /// Terminated feedback/input-flow cancellation estimate, not ABCD growth.
    pub condition_estimate:f64,
    /// Exact legacy-bit compatibility or the stable composition route.
    pub composition:compose::CompositionMode,
}

/// Outward volume-velocity transfer at an open or vented tone hole's flanged mouth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpenHoleFlow {
    /// Axial coordinate of the tone-hole centre from the duct inlet [m].
    pub axial_position_m: f64,
    /// Effective radiating radius `b sqrt(sigma)` at the chimney mouth [m].
    pub effective_radius_m: f64,
    /// Physical plus inner-matching chimney length `h + t_i` [m].
    pub chimney_length_m: f64,
    /// Outward volume velocity at the flanged chimney mouth over inlet volume velocity.
    pub u_hole_over_u_in: C64,
    /// Physical volume velocity entering the open chimney shunt over inlet
    /// volume velocity; the vent fraction is already included.
    pub u_chimney_in_over_u_in: C64,
    /// Natural geometric WDF port reference impedance
    /// `Z_{0,port} = rho*c / A_h + sigma * rho*c / (2 A_b)` [Pa*s/m^3].
    /// This positive wave reference does not replace the physical port load.
    pub shunt_port_reference_pa_s_m3: f64,
    /// Orifice quadratic coefficient `K = rho / (2 C_vc^2 A_h^2)` [Pa*s^2/m^6]
    /// (`0.0` when `LossModel::Lossless`).
    pub orifice_quadratic_coeff_pa_s2_m6: f64,
    /// Passive 1-port reflection `S_0(omega) = (Z_net(omega) - Z_{0,port}) / (Z_net(omega) + Z_{0,port})`
    /// looking into the chimney + bore junction from the orifice port.
    /// `Z_net` relates orifice pressure drop to the physical open volume flow:
    /// `Z_open / sigma + 1 / (Y_left + Y_right + (1-sigma) Y_closed)`.
    pub shunt_port_reflection: C64,
}

/// Viscothermal wavenumber and characteristic impedance for a tube of
/// the given radius: the Zwikker–Kosten wide-tube first order, derived
/// entirely from the first-principles [`GasState`].
///
/// # Errors
/// [`DuctError`] on bad inputs, viscous or active thermal shear below
/// [`MIN_SHEAR_NUMBER`], or thermal coupling outside the wide-tube envelope.
pub fn segment_wave(
    state: &GasState,
    radius: f64,
    omega: f64,
    loss: LossModel,
) -> Result<SegmentWave, DuctError> {
    validate_gas(state)?;
    if !(radius > 0.0 && radius.is_finite()) {
        return Err(DuctError::BadParameter {
            what: "radius must be positive and finite",
        });
    }
    if !(omega > 0.0 && omega.is_finite()) {
        return Err(DuctError::BadParameter {
            what: "frequency must be positive and finite",
        });
    }
    let area = core::f64::consts::PI * radius * radius;
    let k0 = omega / state.sound_speed;
    let z0 = state.density * state.sound_speed / area;
    match loss {
        LossModel::Lossless => {
            let acoustic = fs_material::fluid_acoustics::FluidAcousticState::try_new(
                state.density,
                state.sound_speed,
            )
            .map_err(|_| DuctError::BadParameter {
                what: "lossless gas acoustic coefficients must be finite and positive",
            })?;
            fluid::wave_from_state(&acoustic, radius, omega)
        }
        LossModel::WideTube => wide_tube_wave(state, radius, omega, k0, z0, true),
        LossModel::Bessel => bessel_wave(state, radius, omega),
    }
}

/// Fold a locally reacting wall into a gas [`SegmentWave`].
///
/// Reconstructs the telegraph pair `Z' = i k Zc`, `Y' = i k / Zc`
/// (`Im Z' > 0` for inertance, same as Poiseuille), adds the wall
/// shunt with Im flipped from the `e^{-iωt}` [`WallPin`] into that
/// telegraph convention, and rebuilds Helmholtz `k` (`e^{ikx}`) and
/// `Zc`. `slant` is `√(1 + (dr/dx)²)` so `Y'` is per *axial* metre
/// on the physical surface (`1` on a cylinder).
fn apply_wall_to_wave(
    wave: SegmentWave,
    radius: f64,
    omega: f64,
    wall: &WallPin,
    slant: f64,
) -> Result<SegmentWave, DuctError> {
    if !(slant > 0.0 && slant.is_finite()) {
        return Err(DuctError::BadParameter {
            what: "wall slant must be positive and finite",
        });
    }
    let y_phs =
        wall_admittance_per_metre(wall, radius, omega).map_err(|_| DuctError::BadParameter {
            what: "wall pin surface density, stiffness, and resistance",
        })?;
    apply_wall_admittance_to_wave(wave, radius, y_phs, slant)
}

// One constitutive-to-wave map for constant pins and source-owned wall laws.
fn apply_wall_admittance_to_wave(
    wave: SegmentWave, radius: f64, y_phs: C64, slant: f64,
) -> Result<SegmentWave, DuctError> {
    if !slant.is_finite() || slant <= 0.0 || !y_phs.re.is_finite() || !y_phs.im.is_finite() {
        return Err(DuctError::BadParameter { what: "wall admittance and surface slope must be finite" });
    }
    // Cylinder `Y' = 2πa/Z'` is per axial metre. A taper's surface
    // element is `ds = slant dx`.
    let y_w = C64::new(y_phs.re, -y_phs.im).scale(slant);
    // The basis pair is `e^{-iωt}`: `Z'₋ = −i k Zc`, `Y'₋ = −i k / Zc`.
    // The telegraph pair is its conjugate. `i k Zc` is not: for a lossy
    // wave it flips the sign of the series resistance.
    let minus_j = C64::new(0.0, -1.0);
    let z_series = (minus_j * wave.wavenumber * wave.characteristic_impedance).conj();
    let y_gas = (minus_j * wave.wavenumber * wave.characteristic_impedance.recip()).conj();
    let y_shunt = y_gas + y_w;
    if y_shunt.abs() < 1.0e-30 {
        return Err(DuctError::BadParameter {
            what: "wall shunt cancelled the gas admittance",
        });
    }
    let (k, zc) = helmholtz_wave_from_telegraph(z_series, y_shunt);
    let area = core::f64::consts::PI * radius * radius;
    Ok(SegmentWave {
        wavenumber: k,
        characteristic_impedance: zc,
        specific_impedance: zc.scale(area),
        shear_number: wave.shear_number,
    })
}

/// Pick `±k` in the first quadrant when either sign lives there;
/// otherwise keep `Im k >= 0` (decay under `e^{ikx}`).
fn select_forward_decaying(k: C64) -> C64 {
    let flip = k.scale(-1.0);
    if k.re >= 0.0 && k.im >= 0.0 {
        k
    } else if flip.re >= 0.0 && flip.im >= 0.0 {
        flip
    } else if k.im >= 0.0 {
        k
    } else {
        flip
    }
}

/// Telegraph `γ = √(Z'Y')` (`Re γ ≥ 0`, `Im γ ≥ 0` for a +iω
/// passive pair) to the Helmholtz `k` the basis uses (`e^{ikx}`,
/// `Im k ≥ 0` is decay). That is `(Im γ, Re γ)`, not `-i γ`:
/// `-i(α+iβ) = β−iα` is the growing wave.
fn helmholtz_from_telegraph(mut gamma: C64) -> C64 {
    if gamma.im < 0.0 {
        gamma = gamma.scale(-1.0);
    }
    select_forward_decaying(C64::new(gamma.im, gamma.re))
}

/// `e^{-iωt}` basis `(k, Zc)` from a `+iω` telegraph pair `(Z', Y')`.
///
/// `k = i conj(γ)` for the decaying `γ = √(Z'Y')`, and `Zc` is tied
/// to that same `k` through `k Zc = i Z'₋ = i conj(Z')`, so the pair
/// cannot land on opposite branches. `Zc = conj(Z'/γ)`: the telegraph
/// `√(Z'/Y')` itself is the `+iω` value, and using it unconjugated left
/// `k Zc` real in the diffusive limit, so an open narrow tube read
/// `Z_in(0⁺) = −i R'L` (a frequency-independent reactance).
fn helmholtz_wave_from_telegraph(z_series: C64, y_shunt: C64) -> (C64, C64) {
    let k = helmholtz_from_telegraph((z_series * y_shunt).sqrt());
    let zc = C64::new(0.0, 1.0) * z_series.conj() / k;
    (k, zc)
}

// The numerical wall-diffusion law needs these five coefficients, not an
// ideal-gas EOS. `gamma` means the actual Cp/Cv ratio. Legacy gas callers
// retain their original checked Pr arithmetic; generic fluids use the shared
// material snapshot. Neither route constructs a gas from liquid coefficients.
#[derive(Clone, Copy, Debug)]
struct WallDiffusionInputs {
    density: f64,
    sound_speed: f64,
    dynamic_viscosity: f64,
    gamma: f64,
    prandtl: f64,
}

impl WallDiffusionInputs {
    fn from_gas(state: &GasState) -> Self {
        Self {
            density: state.density,
            sound_speed: state.sound_speed,
            dynamic_viscosity: state.dynamic_viscosity,
            gamma: state.gamma,
            prandtl: state.prandtl,
        }
    }
}

fn wide_tube_wave(
    state: &GasState,
    radius: f64,
    omega: f64,
    k0: f64,
    z0: f64,
    refuse_narrow: bool,
) -> Result<SegmentWave, DuctError> {
    wide_tube_wave_from_inputs(&WallDiffusionInputs::from_gas(state), radius, omega, k0, z0, refuse_narrow)
}

fn wide_tube_wave_from_inputs(
    state: &WallDiffusionInputs,
    radius: f64,
    omega: f64,
    k0: f64,
    z0: f64,
    refuse_narrow: bool,
) -> Result<SegmentWave, DuctError> {
    let rv = radius * (state.density * omega / state.dynamic_viscosity).sqrt();
    if !(rv.is_finite() && rv > 0.0) {
        return Err(DuctError::BadParameter { what: "wide-tube shear number must be finite and positive" });
    }
    if refuse_narrow && rv < MIN_SHEAR_NUMBER {
        return Err(DuctError::TooNarrow { shear_number: rv });
    }
    // A low-Pr fluid can have a thin viscous layer but a thick thermal layer.
    // Both original gas and generic fluid callers enforce the SAME physical
    // envelope here. Cp=Cv removes the thermal channel exactly.
    if refuse_narrow && state.gamma > 1.0 {
        let thermal_shear = rv * state.prandtl.sqrt();
        if !thermal_shear.is_finite() || thermal_shear < MIN_SHEAR_NUMBER {
            return Err(DuctError::BadParameter {
                what: "wide-tube thermal shear must reach MIN_SHEAR_NUMBER; use Bessel for a thick thermal layer",
            });
        }
        if (state.gamma - 1.0) / thermal_shear > 1.0 / MIN_SHEAR_NUMBER {
            return Err(DuctError::BadParameter {
                what: "wide-tube coupled thermal correction exceeds the first-order envelope; use Bessel",
            });
        }
    }
    let thermal = (state.gamma - 1.0) / state.prandtl.sqrt();
    let scale = 1.0 / (core::f64::consts::SQRT_2 * rv);
    // (1 + i) scale (1 +- thermal): Im k > 0 decays under
    // e^{i(kx - omega t)}. The eps_k signs are pinned by the
    // passivity/flattening/Q oracles; eps_z is pinned by the
    // independent sqrt(Z_series/Y_shunt) route oracle (a
    // review found every eps_z mutation survived the physics
    // oracles — the impedance correction needs its own pin).
    let eps_k = C64::new(1.0, 1.0).scale(scale * (1.0 + thermal));
    let eps_z = C64::new(1.0, 1.0).scale(scale * (1.0 - thermal));
    Ok(SegmentWave {
        wavenumber: (C64::ONE + eps_k).scale(k0),
        characteristic_impedance: (C64::ONE + eps_z).scale(z0),
        specific_impedance: (C64::ONE + eps_z).scale(state.density * state.sound_speed),
        shear_number: rv,
    })
}

/// Full Zwikker–Kosten `k` and `Zc` from `F(r_v)` at this frequency.
fn bessel_wave(state: &GasState, radius: f64, omega: f64) -> Result<SegmentWave, DuctError> {
    bessel_wave_from_inputs(&WallDiffusionInputs::from_gas(state), radius, omega)
}

fn bessel_wave_from_inputs(state: &WallDiffusionInputs, radius: f64, omega: f64) -> Result<SegmentWave, DuctError> {
    let (z_series, y_shunt, rv) = bessel_telegraph_pair_from_inputs(state, radius, omega)?;
    let (k, zc) = helmholtz_wave_from_telegraph(z_series, y_shunt);
    let area = core::f64::consts::PI * radius * radius;
    Ok(SegmentWave { wavenumber: k, characteristic_impedance: zc,
        specific_impedance: zc.scale(area), shear_number: rv })
}

/// Exact per-length Z' and Y' before the square roots; retaining these
/// avoids ill-conditioned recovery of the small inertive part from k*Zc.
fn bessel_telegraph_pair(state: &GasState, radius: f64, omega: f64) -> Result<(C64, C64, f64), DuctError> {
    bessel_telegraph_pair_from_inputs(&WallDiffusionInputs::from_gas(state), radius, omega)
}

// Inside a `section_memo` scope the pair is served by the exact bits of these seven inputs, which are every value
// `bessel_telegraph_pair_fresh` reads (MB 27387 item 2); outside a scope it is the fresh evaluation.
fn bessel_telegraph_pair_from_inputs(state: &WallDiffusionInputs, radius: f64, omega: f64) -> Result<(C64, C64, f64), DuctError> {
    section_memo::served_or_computed(
        [radius, omega, state.density, state.sound_speed, state.dynamic_viscosity, state.gamma, state.prandtl],
        || bessel_telegraph_pair_fresh(state, radius, omega),
    )
}

fn bessel_telegraph_pair_fresh(state: &WallDiffusionInputs, radius: f64, omega: f64) -> Result<(C64, C64, f64), DuctError> {
    if ![radius,omega,state.density,state.sound_speed,state.dynamic_viscosity,state.prandtl]
        .iter().all(|v|v.is_finite() && *v>0.0)
        || !(state.gamma>=1.0 && state.gamma.is_finite()) {
        return Err(DuctError::BadParameter { what: "Bessel physical parameters" });
    }
    let rv = radius * det::sqrt(state.density * omega / state.dynamic_viscosity);
    if !(rv > 0.0 && rv.is_finite()) {
        return Err(DuctError::BadParameter {
            what: "Bessel shear number",
        });
    }
    let den = zk_one_minus_f(rv).map_err(|_| DuctError::BadParameter { what: "Bessel 1-F_v" })?;
    // Cp == Cv has no thermal-compression coupling. Do not request a thermal
    // diffusion evaluation that cannot affect this physical response.
    let f_t = if state.gamma == 1.0 {
        C64::ZERO
    } else {
        let rt = rv * det::sqrt(state.prandtl);
        zwikker_kosten_f(rt).map_err(|_| DuctError::BadParameter { what: "Bessel F_t" })?
    };
    let area = core::f64::consts::PI * radius * radius;
    let jw = C64::new(0.0, omega);
    let z_series = jw.scale(state.density / area) / den;
    let y_shunt = jw.scale(area / (state.density * state.sound_speed * state.sound_speed))
        * (C64::ONE + f_t.scale(state.gamma - 1.0));
    if !(z_series.re >= 0.0 && z_series.im > 0.0 && y_shunt.re >= 0.0 && y_shunt.im > 0.0)
        || ![z_series.re,z_series.im,y_shunt.re,y_shunt.im].iter().all(|v|v.is_finite()) {
        return Err(DuctError::BadParameter { what: "Bessel passive series/shunt response" });
    }
    Ok((z_series, y_shunt, rv))
}

fn cis(theta: f64) -> C64 {
    C64::new(det::cos(theta), det::sin(theta))
}

/// `e^{i z}` for complex `z = a + b i`: `e^{-b} (cos a + i sin a)`.
fn exp_i(z: C64) -> C64 {
    cis(z.re).scale(det::exp(-z.im))
}

/// Basis solution pair `(p, U)` for one segment at axial position `t`
/// in `[0, length]`, under `e^{-i omega t}` with `U = S p'/(i omega
/// rho)`. Cylinder: plane waves `e^{+-ikt}`. Cone: spherical waves
/// `e^{+-ikx}/x` with `x` the distance from the (virtual) apex and the
/// area growing as `x^2`.
fn basis_pair(segment: &Segment, wave: &SegmentWave, t: f64, forward: bool) -> (C64, C64) {
    let k = wave.wavenumber;
    let sign = if forward { 1.0 } else { -1.0 };
    // Transmission-line series relation U = S p' / (i k z_specific):
    // for the forward cylinder wave this gives U = p S / z_specific
    // exactly, so the ZK impedance correction (complex effective
    // density) enters the propagation. Under e^{-i omega t} the
    // lossless limit reduces to U = S p'/(i omega rho).
    let series = (C64::new(0.0, 1.0) * k * wave.specific_impedance).recip();
    match *segment {
        Segment::Cylinder { radius, .. } => {
            let area = core::f64::consts::PI * radius * radius;
            // p = e^{+- i k t}; p' = +- i k p.
            let p = exp_i(k.scale(sign * t));
            let dp = C64::new(0.0, 1.0) * k.scale(sign) * p;
            (p, dp.scale(area) * series)
        }
        Segment::Cone {
            inlet_radius,
            outlet_radius,
            length,
        } => {
            // Linear taper r(t) = r1 + (r2 - r1) t / L; apex at
            // x = 0 with x(t) = x1 + t, x1 = r1 L / (r2 - r1) for an
            // expanding cone (contracting handled by the same algebra
            // with x decreasing; a zero-taper cone is delegated to the
            // cylinder basis by the caller).
            let slope = (outlet_radius - inlet_radius) / length;
            let x1 = inlet_radius / slope;
            let x = x1 + t;
            let r = inlet_radius + slope * t;
            let area = core::f64::consts::PI * r * r;
            // p = e^{+- i k x}/x; p' = (+- i k - 1/x) p.
            let p = exp_i(k.scale(sign * x)).scale(1.0 / x);
            let dp = (C64::new(0.0, sign) * k - C64::from_re(1.0 / x)) * p;
            (p, dp.scale(area) * series)
        }
        Segment::ToneHole { .. } | Segment::Profile { .. } => {
            unreachable!("tone holes are handled by the chain loop, not the basis builder")
        }
    }
}

/// Series wall law on a short chimney of length `length`.
///
/// Returns `(R, L)` under `e^{-iωt}` (`Z = R - i ω L`). A compact
/// hole is too short for a 2-port wave: this is the same lumped
/// Bessel pin the bore uses, never a WideTube
/// refusal (chimneys sit below `r_v = 10`).
#[allow(dead_code)] // staged physics variant; deletion needs owner permission (repo RULE 1)
fn chimney_series(
    state: &GasState,
    radius: f64,
    length: f64,
    omega: f64,
    loss: LossModel,
) -> Result<(f64, f64), DuctError> {
    if ![radius,omega,state.density].iter().all(|v|v.is_finite() && *v>0.0)
        || !(length>=0.0 && length.is_finite()) {
        return Err(DuctError::BadParameter { what:"chimney series parameters" });
    }
    let area = core::f64::consts::PI * radius * radius;
    let l0 = state.density * length / area;
    match loss {
        LossModel::Lossless => Ok((0.0, l0)),
        LossModel::WideTube => {
            let rv = radius * (state.density * omega / state.dynamic_viscosity).sqrt();
            let r_s = if rv > 0.0 && rv.is_finite() {
                omega * l0 * core::f64::consts::SQRT_2 / rv
            } else {
                0.0
            };
            Ok((r_s.max(0.0), l0))
        }
        LossModel::Bessel => {
            let (z_prime, _, _) = bessel_telegraph_pair(state, radius, omega)?;
            Ok((
                z_prime.re * length,
                z_prime.im / omega * length,
            ))
        }
    }
}

#[allow(dead_code)] // staged physics variant; deletion needs owner permission (repo RULE 1)
fn chimney_thermal_g(
    state: &GasState,
    radius: f64,
    compliance: f64,
    omega: f64,
    loss: LossModel,
) -> Result<f64, DuctError> {
    if ![radius,compliance,omega].iter().all(|v|v.is_finite() && *v>0.0) {
        return Err(DuctError::BadParameter { what: "chimney thermal parameters" });
    }
    if matches!(loss, LossModel::Lossless) { return Ok(0.0); }
    let rv = radius * det::sqrt(state.density * omega / state.dynamic_viscosity);
    let ft=zwikker_kosten_f(rv*det::sqrt(state.prandtl))
        .map_err(|_|DuctError::BadParameter { what:"Bessel thermal shear number" })?;
    let value=-omega*compliance*(state.gamma-1.0)*ft.im;
    if !(value>=0.0 && value.is_finite()) {
        return Err(DuctError::BadParameter { what:"Bessel chimney thermal conductance" });
    }
    Ok(value)
}

/// Shunt impedance of a tone hole at `omega`.
///
/// The chimney is a short cylinder: OPEN is that run plus a
/// flanged mouth (the inner matching on `b/a`, Lefebvre and Scavone
/// 2012 Eq. 13 from Dubos et al. 1999 Eq. 73, is extra
/// length; the `0.8216 b` mass lives in the termination, or
/// the Rayleigh piston above `ka = 1`). CLOSED is the same
/// run with a rigid cap. A compact chimney reprints the
/// lumped `L` / `C` plus wall law; a long one carries its
/// own quarter-wave. WideTube on the chimney is Bessel
/// so a narrow neck does not raise the bore's `r_v` refusal
/// without a narrow/wide model switch.
///
/// # Errors
/// [`DuctError`] from the chimney line or a bad radius.
pub fn tone_hole_shunt(
    state: &GasState,
    hole_radius: f64,
    chimney_height: f64,
    hole_state: HoleState,
    omega: f64,
    loss: LossModel,
    bore_radius: f64,
) -> Result<C64, DuctError> {
    tone_hole_shunt_wall(
        state,
        hole_radius,
        chimney_height,
        hole_state,
        omega,
        loss,
        bore_radius,
        None,
    )
}

/// [`tone_hole_shunt`] with the same [`WallPin`] the bore uses.
///
/// The chimney is a one-segment cylinder; `None` is rigid.
///
/// # Errors
/// As [`tone_hole_shunt`].
#[allow(clippy::too_many_arguments)] // one coherent physics record/assembler
pub fn tone_hole_shunt_wall(
    state: &GasState,
    hole_radius: f64,
    chimney_height: f64,
    hole_state: HoleState,
    omega: f64,
    loss: LossModel,
    bore_radius: f64,
    wall: Option<&WallPin>,
) -> Result<C64, DuctError> {
    tone_hole_shunt_with_wall(state, hole_radius, chimney_height, hole_state,
        omega, loss, bore_radius, WallModel::from_pin(wall))
}

#[allow(clippy::too_many_arguments)]
fn tone_hole_shunt_with_wall(
    state: &GasState, hole_radius: f64, chimney_height: f64, hole_state: HoleState,
    omega: f64, loss: LossModel, bore_radius: f64, wall: WallModel<'_>,
) -> Result<C64, DuctError> {
    tone_hole_shunt_in_exterior_with_wall(
        state,
        state,
        hole_radius,
        chimney_height,
        hole_state,
        omega,
        loss,
        bore_radius,
        wall,
    )
}

#[allow(clippy::too_many_arguments)]
fn tone_hole_shunt_in_exterior_with_wall(
    state: &GasState,
    exterior: &GasState,
    hole_radius: f64,
    chimney_height: f64,
    hole_state: HoleState,
    omega: f64,
    loss: LossModel,
    bore_radius: f64,
    wall: WallModel<'_>,
) -> Result<C64, DuctError> {
    let sigma = hole_sigma(hole_state);
    if sigma > 0.0 && sigma < 1.0 {
        let z_o = tone_hole_shunt_in_exterior_with_wall(
            state,
            exterior,
            hole_radius,
            chimney_height,
            HoleState::Open,
            omega,
            loss,
            bore_radius,
            wall,
        )?;
        let z_c = tone_hole_shunt_in_exterior_with_wall(
            state,
            exterior,
            hole_radius,
            chimney_height,
            HoleState::Closed,
            omega,
            loss,
            bore_radius,
            wall,
        )?;
        return Ok((z_o.recip().scale(sigma) + z_c.recip().scale(1.0 - sigma)).recip());
    }
    if sigma <= 0.0 {
        return chimney_line_impedance_with_wall(
            state,
            exterior,
            hole_radius,
            chimney_height,
            omega,
            loss,
            Termination::Closed,
            wall,
        );
    }
    let inner = side_hole_inner_length(hole_radius, bore_radius);
    chimney_line_impedance_with_wall(
        state,
        exterior,
        hole_radius,
        chimney_height + inner,
        omega,
        loss,
        Termination::FlangedOpen,
        wall,
    )
}

/// Input impedance of a one-segment chimney. WideTube is
/// Bessel so a compact neck never trips the bore floor or
/// a narrow/wide model jump.
fn chimney_line_impedance_with_wall(
    state: &GasState,
    exterior: &GasState,
    radius: f64,
    length: f64,
    omega: f64,
    loss: LossModel,
    termination: Termination,
    wall: WallModel<'_>,
) -> Result<C64, DuctError> {
    if !(radius > 0.0 && length > 0.0 && radius.is_finite() && length.is_finite()) {
        return Err(DuctError::BadParameter {
            what: "chimney radius and length must be positive and finite",
        });
    }
    let chimney_loss = match loss {
        LossModel::WideTube => LossModel::Bessel,
        other => other,
    };
    let duct = Duct {
        segments: vec![Segment::Cylinder { radius, length }],
    };
    Ok(exterior::input_impedance(&duct, state, exterior, omega, chimney_loss, termination, wall)?.impedance)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn chimney_open_response_with_wall(
    state: &GasState,
    exterior: &GasState,
    hole_radius: f64,
    chimney_height: f64,
    bore_radius: f64,
    omega: f64,
    loss: LossModel,
    lengths: hole_lengths::HoleLengths,
    wall: WallModel<'_>,
) -> Result<(DuctResponse, f64), DuctError> {
    let inner = lengths.open_extra_m(
        hole_radius, chimney_height, bore_radius, omega / state.sound_speed);
    let length = chimney_height + inner;
    if !(hole_radius > 0.0 && length > 0.0 && hole_radius.is_finite() && length.is_finite()) {
        return Err(DuctError::BadParameter {
            what: "chimney radius and length must be positive and finite",
        });
    }
    let chimney_loss = match loss {
        LossModel::WideTube => LossModel::Bessel,
        other => other,
    };
    let duct = Duct {
        segments: vec![Segment::Cylinder {
            radius: hole_radius,
            length,
        }],
    };
    Ok((
        exterior::input_impedance(
            &duct,
            state,
            exterior,
            omega,
            chimney_loss,
            Termination::FlangedOpen,
            wall,
        )?,
        length,
    ))
}

fn mul2(a: [C64; 4], b: [C64; 4]) -> [C64; 4] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct OpenHoleSite {
    pub axial_position_m: f64,
    pub effective_radius_m: f64,
    pub bore_radius_m: f64,
}

pub(crate) fn collect_open_hole_sites(duct: &Duct) -> Vec<OpenHoleSite> {
    let mut sites = Vec::new();
    let mut x = 0.0;
    for s in &duct.segments {
        if let Segment::ToneHole {
            hole_radius,
            bore_radius,
            state: hs,
            ..
        } = *s
        {
            let sigma = hole_sigma(hs);
            if sigma > 0.0 {
                sites.push(OpenHoleSite {
                    axial_position_m: x,
                    effective_radius_m: hole_radius * det::sqrt(sigma),
                    bore_radius_m: bore_radius,
                });
            }
        } else {
            x += s.axial_length();
        }
    }
    sites
}

/// Steady thin-plate vena-contracta coefficient
/// $C_{\text{vc}} = \pi / (\pi + 2) \approx 0.61$ (Kirchhoff free-streamline
/// contraction of a plane jet): a textbook value, not a tone-hole measurement.
/// Neither printed law below carries it: see [`open_hole_orifice_quadratic_coeff`].
pub const SHARP_EDGE_VENA_CONTRACTA: f64 = 0.61;

/// Quasi-steady orifice separation quadratic loss coefficient
/// $K = \rho / (2 C_{\text{vc}}^2 A_h^2)$ [$\text{Pa}\cdot\text{s}^2/\text{m}^6$]
/// for an open or vented hole of effective radius $b_{\text{eff}} = b\sqrt{\sigma}$.
///
/// Printed anchors, in this form (first harmonic of $K|U|U$, so the resistance
/// is $(4 c_d / 3\pi)\,\rho\hat v / A$ with $c_d = 1 / C_{\text{vc}}^2$):
/// Atig, Dalmont and Gilbert 2004 (*C. R. Mécanique* 332:299-304) Eq. 3,
/// $Z_{nl}/Z_c = (2 c_d / 3\pi) M$ with their $c_d = 2$ (thin-walled unflanged
/// open end of a tube) or $13/9$ (flanged), is $C_{\text{vc}} = 1$ or $1.18$;
/// the hole-branch term $K_h Z_{ch} v_{\text{RMS}} / c_0$, $K_h = 0.5$, of the
/// sharp-edged side hole of Dalmont et al. 2002 (*Acta Acust. united Ac.*
/// 88:567-575) as quoted by Szwarcberg et al. 2024 (*JASA*, Sec. III.2.1) is
/// $C_{\text{vc}} = 1.096$ (its series term and the $K_a Z_c / 4$ shunt term have
/// no port here). The 0.61 above is the steady plate value and gives a $K$ 2.7
/// times Atig's $c_d = 2$ reading and 3.2 times the side-hole $K_h$ reading.
///
/// Returns `0.0` when `loss == LossModel::Lossless` so lossless ducts stay
/// strictly conservative.
#[must_use]
pub fn open_hole_orifice_quadratic_coeff(
    state: &GasState,
    loss: LossModel,
    effective_hole_radius_m: f64,
) -> f64 {
    if loss == LossModel::Lossless
        || !effective_hole_radius_m.is_finite()
        || effective_hole_radius_m <= 0.0
    {
        return 0.0;
    }
    let area_h = core::f64::consts::PI * effective_hole_radius_m * effective_hole_radius_m;
    state.density
        / (2.0 * SHARP_EDGE_VENA_CONTRACTA * SHARP_EDGE_VENA_CONTRACTA * area_h * area_h)
}

/// Compact T-junction: series `Z_s/2`, shunt `Z_h`, series `Z_s/2`.
///
/// `Z_s = −i ω ρ t_s / S` under `e^{-iωt}` with Nederveen
/// [`side_hole_series_length`] (open holes only; a closed pad is
/// still a pure shunt).
#[allow(clippy::too_many_arguments)] // one coherent physics record/assembler
fn tone_hole_t_junction(
    state: &GasState,
    hole_radius: f64,
    chimney_height: f64,
    hole_state: HoleState,
    omega: f64,
    loss: LossModel,
    bore_radius: f64,
    extra_series_m: f64,
    wall: Option<&WallPin>,
) -> Result<[C64; 4], DuctError> {
    tone_hole_t_junction_with_wall(
        state,
        hole_radius,
        chimney_height,
        hole_state,
        omega,
        loss,
        bore_radius,
        extra_series_m,
        WallModel::from_pin(wall),
    )
}

#[allow(clippy::too_many_arguments)]
fn tone_hole_t_junction_with_wall(
    state: &GasState,
    hole_radius: f64,
    chimney_height: f64,
    hole_state: HoleState,
    omega: f64,
    loss: LossModel,
    bore_radius: f64,
    extra_series_m: f64,
    wall: WallModel<'_>,
) -> Result<[C64; 4], DuctError> {
    tone_hole_t_junction_in_exterior_with_wall(
        state,
        state,
        hole_radius,
        chimney_height,
        hole_state,
        omega,
        loss,
        bore_radius,
        extra_series_m,
        wall,
    )
}

#[allow(clippy::too_many_arguments)]
fn tone_hole_t_junction_in_exterior_with_wall(
    state: &GasState,
    exterior: &GasState,
    hole_radius: f64,
    chimney_height: f64,
    hole_state: HoleState,
    omega: f64,
    loss: LossModel,
    bore_radius: f64,
    extra_series_m: f64,
    wall: WallModel<'_>,
) -> Result<[C64; 4], DuctError> {
    let zh = tone_hole_shunt_in_exterior_with_wall(
        state,
        exterior,
        hole_radius,
        chimney_height,
        hole_state,
        omega,
        loss,
        bore_radius,
        wall,
    )?;
    let shunt = [C64::ONE, C64::ZERO, zh.recip(), C64::ONE];
    let sigma = hole_sigma(hole_state);
    if sigma <= 0.0 {
        return Ok(shunt);
    }
    let ts = side_hole_series_length(hole_radius, bore_radius) * sigma + extra_series_m;
    if ts == 0.0 {
        return Ok(shunt);
    }
    let area = core::f64::consts::PI * bore_radius * bore_radius;
    let zs = C64::new(0.0, -omega * state.density * ts / area);
    let half = zs.scale(0.5);
    let series = [C64::ONE, half, C64::ZERO, C64::ONE];
    Ok(mul2(mul2(series, shunt), series))
}

/// Enough spherical substations that each slice's `|Δr|/r` is
/// about 1/5, with at least two and a named refusal above the cap.
/// A lossless cone with no wall
/// stays one transfer (the exact `e^{±ikx}/x` 2-port).
fn cone_loss_slices(r_in: f64, r_out: f64) -> Result<usize, DuctError> {
    ConeSlices::Auto.count(r_in,r_out)
}

// Single midpoint material seam shared by the cone kernel and its
// bitwise ZK cross-check. Constitutive arithmetic stays in segment_wave.
fn cone_midpoint_wave(state:&GasState,ra:f64,rb:f64,omega:f64,loss:LossModel)
    ->Result<SegmentWave,DuctError> {
    segment_wave(state,f64::midpoint(ra,rb),omega,loss)
}

/// Cascaded spherical 2-ports, each with `k, Zc` at the slice's
/// own mid-radius. Mean-radius one-shot is the lossless path
/// with no wall; a wall follows local radius and slant.
fn cone_lossy_matrix(
    inlet_radius: f64,
    outlet_radius: f64,
    length: f64,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    wall: Option<&WallPin>,
) -> Result<([C64; 4], f64), DuctError> {
    cone_lossy_matrix_axis(inlet_radius,outlet_radius,length,state,omega,loss,wall,ConeSlices::Auto)
}

#[allow(clippy::too_many_arguments)]
fn cone_lossy_matrix_axis(
    inlet_radius:f64,outlet_radius:f64,length:f64,state:&GasState,omega:f64,
    loss:LossModel,wall:Option<&WallPin>,slices:ConeSlices,
) -> Result<([C64;4],f64),DuctError> {
    let n = slices.count(inlet_radius,outlet_radius)?;
    let dx = length / n as f64;
    let mut m = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];
    let mut min_rv = f64::INFINITY;
    for i in 0..n {
        let t0 = i as f64 / n as f64;
        let t1 = (i + 1) as f64 / n as f64;
        let ra = inlet_radius + (outlet_radius - inlet_radius) * t0;
        let rb = inlet_radius + (outlet_radius - inlet_radius) * t1;
        let r_loc = f64::midpoint(ra, rb);
        let mut wave = cone_midpoint_wave(state, ra, rb, omega, loss)?;
        if let Some(w) = wall {
            let slope = (rb - ra) / dx;
            let slant = (1.0 + slope * slope).sqrt();
            wave = apply_wall_to_wave(wave, r_loc, omega, w, slant)?;
        }
        min_rv = min_rv.min(wave.shear_number);
        let s = segment_matrix(
            &Segment::Cone {
                inlet_radius: ra,
                outlet_radius: rb,
                length: dx,
            },
            &wave,
        )?;
        m = mul2(m, s);
    }
    Ok((m, min_rv))
}

/// The segment 2-port `[p_in, U_in] = M [p_out, U_out]`, built
/// numerically from the analytic basis (no transcribed matrices).
fn segment_matrix(segment: &Segment, wave: &SegmentWave) -> Result<[C64; 4], DuctError> {
    let length = match *segment {
        Segment::Cylinder { length, .. } | Segment::Cone { length, .. } => length,
        Segment::ToneHole { .. } | Segment::Profile { .. } => {
            unreachable!("tone holes are handled by the chain loop, not the basis builder")
        }
    };
    // Delegate zero-taper cones to the cylinder basis (the apex
    // distance diverges).
    if let Segment::Cone {
        inlet_radius,
        outlet_radius,
        ..
    } = *segment
        && ((outlet_radius - inlet_radius).abs() < 1e-12 * inlet_radius)
    {
        let cyl = Segment::Cylinder {
            radius: inlet_radius,
            length,
        };
        return segment_matrix(&cyl, wave);
    }
    // Columns of the end-state matrices for the two basis solutions.
    let (p1f, u1f) = basis_pair(segment, wave, 0.0, true);
    let (p1b, u1b) = basis_pair(segment, wave, 0.0, false);
    let (p2f, u2f) = basis_pair(segment, wave, length, true);
    let (p2b, u2b) = basis_pair(segment, wave, length, false);
    // M = E1 * E2^{-1} with E = [[p_f, p_b], [U_f, U_b]].
    let e2 = [p2f, p2b, u2f, u2b];
    let lu = lu_complex(&e2, 2).map_err(|_| DuctError::Singular)?;
    // Solve E2^T? lu solves E2 x = b column-wise; we need E1 E2^{-1}:
    // compute columns of E2^{-1} by solving with unit vectors, then
    // multiply.
    let mut inv = [C64::ZERO; 4];
    for col in 0..2 {
        let mut b = [C64::ZERO, C64::ZERO];
        b[col] = C64::ONE;
        lu.solve(&mut b);
        inv[col] = b[0];
        inv[2 + col] = b[1];
    }
    let e1 = [p1f, p1b, u1f, u1b];
    let mut m = [C64::ZERO; 4];
    for row in 0..2 {
        for col in 0..2 {
            m[row * 2 + col] = e1[row * 2] * inv[col] + e1[row * 2 + 1] * inv[2 + col];
        }
    }
    Ok(m)
}

/// Compact-mouth radiation impedance of an open termination.
///
/// Public name for the TMM's radiation loads, including exact thin-wall LS
/// and the legacy low-ka fits. Ideal and closed terminations refuse.
///
/// # Errors
/// [`DuctError::RadiationKaTooLarge`], [`DuctError::LevineSchwingerCutoff`]
/// or [`DuctError::BadParameter`].
pub fn compact_radiation_impedance(
    termination: Termination,
    state: &GasState,
    radius: f64,
    omega: f64,
) -> Result<C64, DuctError> {
    match termination {
        Termination::UnflangedOpen
        | Termination::UnflangedThinWall { .. }
        | Termination::FlangedOpen => {
            termination_impedance(termination, state, radius, omega)?
                .0
                .ok_or(DuctError::BadParameter {
                    what: "open radiation load missing impedance",
                })
        }
        Termination::Closed | Termination::IdealOpen => Err(DuctError::BadParameter {
            what: "compact radiation impedance is defined for radiating mouths only",
        }),
    }
}

/// Original scalar radiation models driven by one actual gas or liquid state.
///
/// The material is evaluated once. Density and adiabatic sound speed drive the
/// same unflanged low-`ka` fit, exact thin-wall Levine--Schwinger integral, or
/// multimodal flanged load as the gas API. The pipe and exterior contain the
/// identical homogeneous fluid. Source errors, frequency/cutoff limits and
/// the supplied LS quadrature remain explicit; no gas surrogate is created.
///
/// These are frozen, linear, stationary, nondispersive exterior models. A
/// liquid free surface, capillary motion, phase transfer, absorption and mean
/// flow need their own boundary/constitutive model. Closed and ideal-open
/// boundaries are not radiating and are refused by this API.
pub fn compact_radiation_impedance_from_material<M: FluidAcoustics + ?Sized>(
    termination: Termination,
    material: &M,
    radius: f64,
    omega: f64,
) -> Result<C64, fluid::FluidDuctError> {
    if matches!(termination, Termination::Closed | Termination::IdealOpen) {
        return Err(DuctError::BadParameter {
            what: "compact radiation impedance is defined for radiating mouths only",
        }
        .into());
    }
    let state = material.acoustic_state()?;
    Ok(
        termination_impedance_from_state(termination, &state, radius, omega)?
            .0
            .ok_or(DuctError::BadParameter {
                what: "open radiation load missing impedance",
            })?,
    )
}

/// Free-field observer amplitude after compact radiation: spherical
/// spreading times ISO 9613-1 molecular absorption.
///
/// Humidity is explicit. This does **not** add Stokes–Kirchhoff on
/// top of ISO (ISO already includes a classical term). `air` is the
/// terrestrial-air admission of `state`'s own composition.
///
/// # Errors
/// [`DuctError::NonTerrestrialAir`] when `air` was not admitted for `state`,
/// ISO window refusals, or a non-positive range.
pub fn absorbed_spherical_pressure(
    mouth_pressure: f64,
    state: &GasState,
    air: &fs_material::iso9613::TerrestrialAir,
    omega: f64,
    range_m: f64,
    relative_humidity: f64,
) -> Result<f64, DuctError> {
    validate_gas(state)?;
    air.check(state).map_err(DuctError::NonTerrestrialAir)?;
    if !(range_m > 0.0 && range_m.is_finite() && mouth_pressure.is_finite()) {
        return Err(DuctError::BadParameter {
            what: "observer range must be positive and pressures finite",
        });
    }
    let alpha = fs_material::iso9613::iso9613_absorption(air, state, relative_humidity, omega).map_err(
        |err| DuctError::BadParameter {
            what: match err {
                fs_material::MaterialError::Parameters { .. } => {
                    "ISO 9613 humidity/temperature/pressure window refused"
                }
                _ => "ISO 9613 evaluation refused",
            },
        },
    )?;
    Ok(mouth_pressure
        * fs_material::iso9613::range_factor(
            range_m,
            alpha,
            fs_material::iso9613::Spreading::Spherical,
        ))
}

/// Termination impedance at the outlet.
///
/// # Errors
/// [`DuctError::RadiationKaTooLarge`] beyond the unflanged low-`ka` fit
/// ceiling or [`FLANGED_MAX_KA`].
fn termination_impedance(
    termination: Termination,
    state: &GasState,
    radius: f64,
    omega: f64,
) -> Result<(Option<C64>, f64), DuctError> {
    validate_gas(state)?;
    let acoustic = FluidAcousticState::try_new(state.density, state.sound_speed).map_err(|_| {
        DuctError::BadParameter {
            what: "duct termination needs representable material acoustic coefficients",
        }
    })?;
    termination_impedance_from_state(termination, &acoustic, radius, omega)
}

fn termination_impedance_from_state(
    termination: Termination,
    state: &FluidAcousticState,
    radius: f64,
    omega: f64,
) -> Result<(Option<C64>, f64), DuctError> {
    match termination {
        Termination::Closed => return Ok((None, 0.0)),
        Termination::IdealOpen => return Ok((Some(C64::ZERO), 0.0)),
        _ => {}
    }
    if !radius.is_finite() || radius <= 0.0 || !omega.is_finite() || omega <= 0.0 {
        return Err(DuctError::BadParameter {
            what: "radiation termination needs positive finite radius and frequency",
        });
    }
    let ka = omega / state.sound_speed_m_s() * radius;
    let area = core::f64::consts::PI * radius * radius;
    let z0 = state.density_kg_m3() * state.sound_speed_m_s() / area;
    if !ka.is_finite() || ka <= 0.0 || !z0.is_finite() || z0 <= 0.0 {
        return Err(DuctError::BadParameter {
            what: "radiation termination acoustic radius and impedance must be representable",
        });
    }
    match termination {
        Termination::Closed => Ok((None, 0.0)),
        Termination::IdealOpen => Ok((Some(C64::ZERO), 0.0)),
        Termination::UnflangedThinWall { quadrature } => Ok((
            Some(levine_schwinger::impedance_from_state(
                state, radius, omega, quadrature,
            )?),
            ka,
        )),
        Termination::UnflangedOpen => {
            if ka > MAX_RADIATION_KA {
                return Err(DuctError::RadiationKaTooLarge { ka, ceiling: MAX_RADIATION_KA });
            }
            // Mass-like reactance is NEGATIVE imaginary under
            // e^{-i omega t} (the fs-bem pinned convention).
            Ok((Some(C64::new(0.25 * ka * ka, -0.6133 * ka).scale(z0)), ka))
        }
        // One multimodal flanged-pipe model for every ka. The old fit
        // (0.8216 a) below ka = 1 and piston (8/(3π) a) above it jumped,
        // which no causal line can realize.
        Termination::FlangedOpen => Ok((
            Some(flanged::flanged_pipe_impedance_from_states(
                state,
                state,
                radius,
                omega,
                flanged::FLANGED_MODES,
            )?),
            ka,
        )),
    }
}

// GasState is public data, so source-derived and caller-supplied snapshots
// must enter the same material-owned EOS, caloric and transport checks.
// This is admission only: no state or coefficient is repaired here.
pub(crate) fn validate_gas(state: &GasState) -> Result<(), DuctError> {
    state.validate_coherence().map_err(|_| DuctError::BadParameter {
        what: "duct requires one coherent material gas state; re-evaluate temperature, pressure and composition together",
    })
}

/// Input impedance of the duct at angular frequency `omega`, derived
/// entirely from the ambient [`GasState`].
///
/// # Errors
/// [`DuctError`] on empty/invalid geometry, the narrow-tube refusal,
/// or the radiation-fit ceiling.
pub fn input_impedance(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    termination: Termination,
) -> Result<DuctResponse, DuctError> {
    input_impedance_wall(duct, state, omega, loss, termination, None)
}

/// [`input_impedance`] with a locally reacting wall.
///
/// The same [`WallPin`] the ODE shunt uses: `Y'` of the gas plus
/// `2π a slant / Z'_w` with `Z'_w = r − iωσ + i K/ω` under
/// `e^{-iωt}` and `slant = √(1+(dr/dx)²)` (`1` on a cylinder).
/// `None` is a rigid wall. Tone-hole chimneys use the same pin.
/// A lossless cone with a wall is sliced like a lossy cone:
/// `Y'` follows the local radius.
///
/// # Errors
/// As [`input_impedance`], plus a bad wall pin.
pub fn input_impedance_wall(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    termination: Termination,
    wall: Option<&WallPin>,
) -> Result<DuctResponse, DuctError> {
    input_impedance_core(
        duct,
        state,
        omega,
        loss,
        LoadSpec::Analytic(termination),
        wall,
    )
}

/// Evaluate the same duct with a complete source-owned local wall response.
/// Every cylinder, cone slice, profile quadrature point and chimney uses the
/// actual radius. Constant pins retain the original arithmetic and API.
///
/// # Errors
/// Existing geometry/gas/load refusals and the wall law's applicability refusal.
pub fn input_impedance_with_wall(
    duct: &Duct, state: &GasState, omega: f64, loss: LossModel,
    termination: Termination, wall: WallModel<'_>,
) -> Result<DuctResponse, DuctError> {
    compose::evaluate_with_wall(duct, state, omega, loss, LoadSpec::Analytic(termination), wall)
}

/// [`input_impedance_with_wall`] plus outward volume-velocity transfers at every
/// open or vented tone hole's flanged mouth, solved from the same chain.
pub fn input_impedance_with_wall_and_holes(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    termination: Termination,
    wall: WallModel<'_>,
) -> Result<(DuctResponse, Vec<OpenHoleFlow>), DuctError> {
    compose::evaluate_with_wall_and_holes(
        duct,
        state,
        omega,
        loss,
        LoadSpec::Analytic(termination),
        wall,
    )
}

/// How the mouth load is supplied to the chain.
#[derive(Clone,Copy)]
enum LoadSpec {
    /// One of the closed analytic terminations (with their own validity
    /// refusals, including the low-`ka` ceiling).
    Analytic(Termination),
    /// A pre-computed load `Z_L` [Pa s/m^3] — measured or baked; carries
    /// NO `ka` ceiling (that lift is the point of tabulated loads).
    Fixed(C64),
}

/// Input impedance with an explicit pre-computed mouth load `Z_L`
/// [Pa s/m^3] — the seam every tabulated/measured radiation load plays
/// through. No `ka` refusal fires on this path: the load's own validity
/// is its producer's receipt (bake table bounds, mesh resolution), not a
/// low-`ka` fit ceiling.
///
/// # Errors
/// As [`input_impedance`], minus the radiation-fit refusals.
pub fn input_impedance_load(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    z_load: C64,
    wall: Option<&WallPin>,
) -> Result<DuctResponse, DuctError> {
    if !(z_load.re.is_finite() && z_load.im.is_finite()) {
        return Err(DuctError::BadParameter {
            what: "tabulated load must be finite",
        });
    }
    input_impedance_core(duct, state, omega, loss, LoadSpec::Fixed(z_load), wall)
}

/// Explicit terminal load with the same complete local wall law.
///
/// # Errors
/// As `input_impedance_load`, including material-wall support refusals.
pub fn input_impedance_load_with_wall(
    duct: &Duct, state: &GasState, omega: f64, loss: LossModel,
    z_load: C64, wall: WallModel<'_>,
) -> Result<DuctResponse, DuctError> {
    if !z_load.re.is_finite() || !z_load.im.is_finite() {
        return Err(DuctError::BadParameter { what: "tabulated load must be finite" });
    }
    compose::evaluate_with_wall(duct, state, omega, loss, LoadSpec::Fixed(z_load), wall)
}

/// [`input_impedance_load_with_wall`] plus outward volume-velocity transfers at
/// every open or vented tone hole's flanged mouth, solved from the same chain.
pub fn input_impedance_load_with_wall_and_holes(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    z_load: C64,
    wall: WallModel<'_>,
) -> Result<(DuctResponse, Vec<OpenHoleFlow>), DuctError> {
    if !z_load.re.is_finite() || !z_load.im.is_finite() {
        return Err(DuctError::BadParameter {
            what: "tabulated load must be finite",
        });
    }
    compose::evaluate_with_wall_and_holes(duct, state, omega, loss, LoadSpec::Fixed(z_load), wall)
}

#[allow(clippy::too_many_lines)] // one coherent physics stage
#[allow(clippy::needless_pass_by_value)] // small spec taken by value keeps the public call sites clean
fn input_impedance_core(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    load: LoadSpec,
    wall: Option<&WallPin>,
) -> Result<DuctResponse, DuctError> {
    compose::evaluate(duct,state,omega,loss,load,wall)
}

// Exact historical operation graph inside the explicit compatibility envelope.
#[allow(clippy::too_many_arguments)]
fn input_impedance_legacy(
    duct:&Duct,state:&GasState,omega:f64,loss:LossModel,load:LoadSpec,wall:Option<&WallPin>,
) -> Result<DuctResponse,DuctError> {
    if duct.segments.is_empty() {
        return Err(DuctError::EmptyDuct);
    }
    for segment in &duct.segments {
        segment.validate()?;
    }
    // Open-hole sites for Nederveen mutual series (near-field
    // beyond the plane-wave cells already in the chain).
    let hole_sites = collect_open_hole_sites(duct);
    // Chain matrix input -> outlet.
    let mut m = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];
    let mut min_rv = f64::INFINITY;
    let mut hole_i = 0usize;
    for segment in &duct.segments {
        let s = if let Segment::Profile { ref profile,steps } = *segment {
            let t=profile::profile_matrix_wall(profile,state,omega,loss,steps,wall)?;
            min_rv=min_rv.min(t.min_shear_number);
            t.matrix
        } else if let Segment::ToneHole {
            hole_radius,
            chimney_height,
            bore_radius,
            state: hole_state,
        } = *segment
        {
            // The chimney is often the narrowest element; its shear
            // number folds into the reported margin, and the same
            // LossModel now sits on the lumped neck (no WideTube
            // refusal — a compact hole is not a 2-port wave).
            if matches!(
                loss,
                LossModel::WideTube | LossModel::Bessel
            ) {
                let rv = hole_radius * (state.density * omega / state.dynamic_viscosity).sqrt();
                min_rv = min_rv.min(rv);
            }
            let mut extra = 0.0;
            if hole_sigma(hole_state) > 0.0 {
                let site = hole_sites[hole_i];
                let (xi, bi, ai) = (
                    site.axial_position_m,
                    site.effective_radius_m,
                    site.bore_radius_m,
                );
                for site_j in &hole_sites {
                    extra += side_hole_mutual_length(
                        bi,
                        site_j.effective_radius_m,
                        ai,
                        (site_j.axial_position_m - xi).abs(),
                    );
                }
                hole_i += 1;
            }
            tone_hole_t_junction_in_exterior_with_wall(
                state,
                state,
                hole_radius,
                chimney_height,
                hole_state,
                omega,
                loss,
                bore_radius,
                extra,
                WallModel::from_pin(wall),
            )?
        } else if let Segment::Cone {
            inlet_radius,
            outlet_radius,
            length,
        } = *segment
            && (wall.is_some() || !matches!(loss, LossModel::Lossless))
        {
            // A wall makes `Y'` (and therefore `k`) vary with local
            // radius and slant, so the lossless one-shot spherical
            // 2-port is no longer exact.
            let (s, rv) = cone_lossy_matrix(
                inlet_radius,
                outlet_radius,
                length,
                state,
                omega,
                loss,
                wall,
            )?;
            min_rv = min_rv.min(rv);
            s
        } else {
            let mut wave = segment_wave(state, segment.mean_radius(), omega, loss)?;
            if let Some(w) = wall {
                wave = apply_wall_to_wave(wave, segment.mean_radius(), omega, w, 1.0)?;
            }
            min_rv = min_rv.min(wave.shear_number);
            segment_matrix(segment, &wave)?
        };
        let mut next = [C64::ZERO; 4];
        for row in 0..2 {
            for col in 0..2 {
                next[row * 2 + col] = m[row * 2] * s[col] + m[row * 2 + 1] * s[2 + col];
            }
        }
        m = next;
    }
    let mouth_radius = duct
        .segments
        .last()
        .expect("non-empty checked above")
        .outlet_radius();
    let (z_load, mouth_ka) = match load {
        LoadSpec::Analytic(termination) => {
            termination_impedance(termination, state, mouth_radius, omega)?
        }
        LoadSpec::Fixed(zl) => (Some(zl), omega * mouth_radius / state.sound_speed),
    };
    // Z_in = (A Z_L + B)/(C Z_L + D); U_mouth/U_in = 1/(C Z_L + D).
    // Closed (U_mouth = 0) is the C, D limit of Z_in with a zero mouth ratio.
    let (impedance, u_mouth_over_u_in, p_mouth_over_u_in) = match z_load {
        Some(zl) => {
            let denom = m[2] * zl + m[3];
            (
                (m[0] * zl + m[1]) * denom.recip(),
                denom.recip(),
                zl * denom.recip(),
            )
        }
        None => (m[0] * m[2].recip(), C64::ZERO, C64::ZERO),
    };
    Ok(DuctResponse {
        omega,
        impedance,
        min_shear_number: min_rv,
        mouth_ka,
        u_mouth_over_u_in,
        p_mouth_over_u_in,
        condition_estimate:1.0,
        composition:compose::CompositionMode::LegacyAbcd,
    })
}

/// A tabulated mouth load `Z_L(omega)` [Pa s/m^3] — the playback side of
/// an offline radiation bake (fs-bem) or a measured bell impedance. The
/// TABLE is the source of truth: queries linearly interpolate between
/// samples and REFUSE outside the support (`FS-DUCT-OUT-OF-TABLE`);
/// nothing extrapolates. Construction enforces passivity
/// (`Re Z >= -tol * |Z|` on every row) so a non-passive table refuses at
/// admission, not mid-synthesis.
#[derive(Debug, Clone)]
pub struct TabulatedLoad {
    omegas: Vec<f64>,
    z: Vec<C64>,
    source_id: String,
    mouth: Option<TabulatedMouth>,
}

/// Physical reference of a measured or baked load, independent of its table grid.
/// The axial coordinate is measured from the consuming duct's inlet. The DC
/// impedance is an explicitly supplied finite, real static limit; an exterior
/// radiation load has zero DC impedance. It is not extrapolated from row one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TabulatedMouth {
    /// Mouth reference plane [m] from the inlet.
    pub axial_position_m: f64,
    /// Circular mouth radius [m].
    pub radius_m: f64,
    /// Exterior medium used to compute or measure the load.
    pub gas: GasState,
    /// Static pressure / volume-flow impedance [Pa s/m^3].
    pub dc_impedance: f64,
}

impl<'a> From<Termination> for MouthLoad<'a> {
    fn from(value: Termination) -> Self { Self::Analytic(value) }
}

impl TabulatedLoad {
    /// Admit a table: strictly increasing positive omegas, finite loads,
    /// passivity within `passivity_tolerance` (relative to each row's
    /// magnitude; 0 demands `Re Z >= 0` exactly).
    ///
    /// # Errors
    /// [`DuctError::BadParameter`] naming the violated admission rule.
    pub fn try_new(
        omegas: Vec<f64>,
        z: Vec<C64>,
        source_id: &str,
        passivity_tolerance: f64,
    ) -> Result<TabulatedLoad, DuctError> {
        if omegas.len() < 2 || omegas.len() != z.len() {
            return Err(DuctError::BadParameter {
                what: "tabulated load needs >= 2 rows with matching lengths",
            });
        }
        #[allow(clippy::nonminimal_bool)] // NaN-aware: the "simpler" form drops the NaN refusal
        if !(omegas[0].is_finite() && omegas[0] > 0.0)
            || !omegas.windows(2).all(|w| w[1].is_finite() && w[1] > w[0])
        {
            return Err(DuctError::BadParameter {
                what: "tabulated omegas must be finite, positive, strictly increasing",
            });
        }
        if !(passivity_tolerance.is_finite() && passivity_tolerance >= 0.0) {
            return Err(DuctError::BadParameter {
                what: "passivity tolerance must be finite and non-negative",
            });
        }
        for zi in &z {
            if !(zi.re.is_finite() && zi.im.is_finite()) {
                return Err(DuctError::BadParameter {
                    what: "tabulated loads must be finite",
                });
            }
            if zi.re < -passivity_tolerance * zi.abs() {
                return Err(DuctError::BadParameter {
                    what: "tabulated load is not passive (Re Z < 0 beyond tolerance)",
                });
            }
        }
        Ok(TabulatedLoad {
            omegas,
            z,
            source_id: source_id.to_string(),
            mouth: None,
        })
    }

    /// Bind the table to its measured/baked mouth and explicit static limit.
    /// This supplies caller-declared physical metadata, not a validation of the
    /// measurement or bake. Time-domain consumers require this binding so that
    /// a changed geometry or medium cannot silently reuse the old load.
    ///
    /// # Errors
    /// Nonphysical geometry, incoherent gas, or negative/nonfinite DC impedance.
    pub fn with_mouth(mut self, mouth: TabulatedMouth) -> Result<Self, DuctError> {
        if !mouth.axial_position_m.is_finite() || mouth.axial_position_m <= 0.0
            || !mouth.radius_m.is_finite() || mouth.radius_m <= 0.0
            || !mouth.dc_impedance.is_finite() || mouth.dc_impedance < 0.0
            || mouth.gas.validate_coherence().is_err()
        {
            return Err(DuctError::BadParameter { what: "tabulated mouth needs positive geometry, coherent gas and nonnegative finite DC impedance" });
        }
        self.mouth = Some(mouth);
        Ok(self)
    }

    /// Explicit physical reference, when supplied by the table producer.
    #[must_use]
    pub fn mouth(&self) -> Option<&TabulatedMouth> { self.mouth.as_ref() }

    /// Check the physical reference before realizing a time-domain load.
    /// Geometry agrees within 1 nm; the resolved exterior gas must agree exactly.
    /// Every stored row must be passive to the line's fixed 1e-12 relative
    /// tolerance, regardless of a looser tolerance used to import source data.
    ///
    /// # Errors
    /// Missing reference, changed mouth geometry, or changed exterior medium.
    pub fn validate_mouth(&self, axial_position_m: f64, radius_m: f64,
        gas: &GasState) -> Result<&TabulatedMouth, DuctError>
    {
        let mouth = self.mouth.as_ref().ok_or(DuctError::BadParameter {
            what: "time-domain tabulated load requires an explicit mouth reference and DC limit",
        })?;
        if !axial_position_m.is_finite() || !radius_m.is_finite()
            || (mouth.axial_position_m - axial_position_m).abs() > 1.0e-9
            || (mouth.radius_m - radius_m).abs() > 1.0e-9 || mouth.gas != *gas
        {
            return Err(DuctError::BadParameter { what: "tabulated load mouth plane, radius or exterior gas does not match the duct" });
        }
        if self.z.iter().any(|z| z.re < -1.0e-12 * z.abs()) {
            return Err(DuctError::BadParameter { what: "time-domain mouth load is not passive at the fixed consumer tolerance" });
        }
        Ok(mouth)
    }

    /// The caller-supplied provenance identity.
    #[must_use]
    pub fn source_id(&self) -> &str {
        &self.source_id
    }

    /// Frequency support [rad/s].
    #[must_use]
    pub fn support(&self) -> (f64, f64) {
        (self.omegas[0], self.omegas[self.omegas.len() - 1])
    }

    /// Linearly interpolated `Z_L(omega)`; refuses outside the support.
    ///
    /// # Errors
    /// [`DuctError::OutOfTable`].
    pub fn z_at(&self, omega: f64) -> Result<C64, DuctError> {
        let (lo, hi) = self.support();
        if !(omega >= lo && omega <= hi) {
            return Err(DuctError::OutOfTable {
                omega,
                omega_lo: lo,
                omega_hi: hi,
            });
        }
        let idx = match self
            .omegas
            .binary_search_by(|w| w.partial_cmp(&omega).expect("finite by admission"))
        {
            Ok(i) => return Ok(self.z[i]),
            Err(i) => i,
        };
        let (wa, wb) = (self.omegas[idx - 1], self.omegas[idx]);
        let t = (omega - wa) / (wb - wa);
        let (za, zb) = (self.z[idx - 1], self.z[idx]);
        Ok(za + (zb - za).scale(t))
    }
}

/// Input impedance against a tabulated mouth load — the `ka` LIFT: the
/// low-`ka` analytic fits keep their `MAX_RADIATION_KA` refusal exactly
/// as before, while measured/baked tables play at any frequency INSIDE
/// their own support and refuse outside it.
///
/// # Errors
/// As [`input_impedance_load`], plus [`DuctError::OutOfTable`].
pub fn input_impedance_tabulated(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    table: &TabulatedLoad,
    wall: Option<&WallPin>,
) -> Result<DuctResponse, DuctError> {
    let z_load = table.z_at(omega)?;
    input_impedance_load(duct, state, omega, loss, z_load, wall)
}

/// Uniformly sampled input-impedance sweep (inclusive endpoints).
///
/// # Errors
/// As for [`input_impedance`].
pub fn impedance_sweep(
    duct: &Duct,
    state: &GasState,
    omega_lo: f64,
    omega_hi: f64,
    count: usize,
    loss: LossModel,
    termination: Termination,
) -> Result<Vec<DuctResponse>, DuctError> {
    if !(omega_hi > omega_lo && omega_lo > 0.0) || count < 2 {
        return Err(DuctError::BadParameter {
            what: "sweep needs omega_hi > omega_lo > 0 and count >= 2",
        });
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let omega = omega_lo + (omega_hi - omega_lo) * i as f64 / (count - 1) as f64;
        out.push(input_impedance(duct, state, omega, loss, termination)?);
    }
    Ok(out)
}

/// Indices of local maxima of `|Z_in|` in a sweep (interior points
/// strictly above both neighbours) — the resonance-peak helper the
/// oracles use.
#[must_use]
pub fn impedance_peaks(sweep: &[DuctResponse]) -> Vec<usize> {
    let mut peaks = Vec::new();
    for i in 1..sweep.len().saturating_sub(1) {
        let a = sweep[i - 1].impedance.abs();
        let b = sweep[i].impedance.abs();
        let c = sweep[i + 1].impedance.abs();
        if b > a && b > c {
            peaks.push(i);
        }
    }
    peaks
}

/// Estimate the first `max_peaks` strict interior maxima of |Z| in Hz.
/// The grid is `[lo_hz, hi_hz)`. The callback receives radians per second
/// so it can use the original wall and termination, including tabulated loads.
/// Interpolate three log magnitudes, keeping the grid centre at a zero flank.
/// This scan can miss narrow peaks. For a linewidth use
/// [`resonance::refine_response_resonance`] on an isolated peak.
///
/// # Errors
/// Reject invalid or non-advancing grids, nonfinite magnitudes and scans
/// exceeding [`resonance::MAX_RESONANCE_EVALUATIONS`]. Propagate load errors.
pub fn impedance_resonance_peaks(
    lo_hz: f64,
    hi_hz: f64,
    step_hz: f64,
    max_peaks: usize,
    mut impedance_at: impl FnMut(f64) -> Result<C64, DuctError>,
) -> Result<Vec<f64>, DuctError> {
    use core::f64::consts::TAU;
    if !(lo_hz > 0.0
        && hi_hz > lo_hz
        && (TAU * hi_hz).is_finite()
        && step_hz > 0.0
        && step_hz.is_finite()
        && lo_hz + step_hz > lo_hz)
    {
        return Err(DuctError::BadParameter {
            what: "resonance scan needs increasing positive frequencies and a finite step",
        });
    }
    let mut peaks = Vec::new();
    let (mut left, mut centre, mut centre_hz) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut i = 0;
    while peaks.len() < max_peaks {
        let hz = lo_hz + i as f64 * step_hz;
        if hz >= hi_hz {
            break;
        }
        if hz <= centre_hz {
            return Err(DuctError::BadParameter {
                what: "resonance grid stopped advancing",
            });
        }
        if i == resonance::MAX_RESONANCE_EVALUATIONS {
            return Err(DuctError::BadParameter {
                what: "resonance scan exceeds the evaluation budget",
            });
        }
        let right = impedance_at(TAU * hz)?.abs();
        if !right.is_finite() {
            return Err(DuctError::BadParameter {
                what: "nonfinite impedance magnitude",
            });
        }
        if i >= 2 && centre > left && centre > right {
            let shift = if left > 0.0 && right > 0.0 {
                let (a, b, c) = (det::ln(left), det::ln(centre), det::ln(right));
                let curvature = a - 2.0 * b + c;
                if curvature < -1e-12 {
                    0.5 * (a - c) / curvature
                } else {
                    0.0
                }
            } else {
                0.0
            };
            peaks.push(centre_hz + shift * step_hz);
        }
        (left, centre, centre_hz) = (centre, right, hz);
        i += 1;
    }
    Ok(peaks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_material::gas::GasSpec;

    fn air() -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air")
    }

    fn cot(x: f64) -> f64 {
        det::cos(x) / det::sin(x)
    }

    #[test]
    fn g1_area_sections_recover_the_quarter_wave_ladder() {
        let gas = air();
        let length = 0.175;
        let area = core::f64::consts::PI * 0.01 * 0.01;
        let duct = Duct::from_area_sections(&[(area, length / 2.0); 2]).unwrap();
        let peaks = impedance_resonance_peaks(80.0, 3200.0, 2.0, 3, |omega| {
            input_impedance_wall(
                &duct,
                &gas,
                omega,
                LossModel::Bessel,
                Termination::IdealOpen,
                None,
            )
            .map(|response| response.impedance)
        })
        .unwrap();
        assert_eq!(peaks.len(), 3);
        for (i, peak) in peaks.into_iter().enumerate() {
            let ideal = (2 * i + 1) as f64 * gas.sound_speed / (4.0 * length);
            assert!((peak / ideal - 1.0).abs() < 0.02, "{peak} Hz vs {ideal} Hz");
        }
    }

    #[test]
    fn g1_resonance_scan_locates_a_peak_between_samples() {
        // An exact parabola in log magnitude peaks between 82 and 84 Hz.
        let peaks = impedance_resonance_peaks(80.0, 88.0, 2.0, 1, |omega| {
            let offset = omega / core::f64::consts::TAU - 83.375;
            Ok(C64::from_re(det::exp(-offset * offset)))
        })
        .unwrap();
        assert_eq!(peaks.len(), 1);
        assert!((peaks[0] - 83.375).abs() < 1e-12);
    }

    #[test]
    fn g0_resonance_scan_refuses_bad_grids_and_stops_at_the_requested_peak() {
        assert!(matches!(
            Duct::from_area_sections(&[]),
            Err(DuctError::EmptyDuct)
        ));
        for section in [(0.0, 0.1), (0.1, f64::NAN), (f64::from_bits(1), 0.1)] {
            assert!(Duct::from_area_sections(&[section]).is_err());
        }
        for step in [0.0, f64::EPSILON, f64::INFINITY, f64::NAN] {
            assert!(impedance_resonance_peaks(80.0, 90.0, step, 1, |_| unreachable!()).is_err());
        }
        let mut samples = [0.0, 2.0, 0.0].into_iter();
        let peaks = impedance_resonance_peaks(80.0, 90.0, 2.0, 1, |_| {
            Ok(C64::from_re(
                samples.next().expect("stop after the falling flank"),
            ))
        })
        .unwrap();
        assert_eq!(peaks, [82.0]);
        assert!(
            impedance_resonance_peaks(80.0, 90.0, 2.0, 1, |_| Ok(C64::from_re(f64::NAN))).is_err()
        );
    }

    #[test]
    fn bessel_keeps_losses_below_the_wide_tube_floor() {
        let state = air();
        // r = 1 mm, f = 40 Hz → rv ≈ 3.3 < 10.
        let wave = segment_wave(
            &state,
            0.001,
            2.0 * core::f64::consts::PI * 40.0,
            LossModel::Bessel,
        )
        .expect("exact Bessel");
        assert!(wave.shear_number < MIN_SHEAR_NUMBER);
        assert!(
            wave.wavenumber.im > 0.0 && wave.wavenumber.re > 0.0,
            "narrow-tube Helmholtz k must decay forward: {:?}",
            wave.wavenumber
        );
        assert!(wave.characteristic_impedance.re > 0.0);
        assert!(
            segment_wave(
                &state,
                0.001,
                2.0 * core::f64::consts::PI * 40.0,
                LossModel::WideTube
            )
            .is_err()
        );
    }

    #[test]
    fn bessel_wave_is_all_regime_and_not_the_wide_tube_pin() {
        let state = air();
        let omega_wide = 2.0 * core::f64::consts::PI * 800.0;
        let omega_narrow = 2.0 * core::f64::consts::PI * 40.0;
        let bessel_w = segment_wave(&state, 0.0075, omega_wide, LossModel::Bessel).expect("wide");
        let tube = segment_wave(&state, 0.0075, omega_wide, LossModel::WideTube).expect("zk1");
        assert!(bessel_w.shear_number > MIN_SHEAR_NUMBER);
        assert!(bessel_w.wavenumber.im > 0.0);
        assert!(bessel_w.characteristic_impedance.re > 0.0);
        let k0 = omega_wide / state.sound_speed;
        assert!(
            bessel_w.wavenumber.re > 4.0 * bessel_w.wavenumber.im.max(1.0e-12),
            "wide Bessel k must be Helmholtz e^{{ikx}}, not telegraph γ ({:?})",
            bessel_w.wavenumber
        );
        assert!(
            (bessel_w.wavenumber.re - k0).abs() < 0.1 * k0,
            "wide Bessel Re k must sit near k0 ({:?} vs {k0})",
            bessel_w.wavenumber
        );
        let dk = (bessel_w.wavenumber.im - tube.wavenumber.im).abs();
        assert!(
            dk > 1.0e-6 * tube.wavenumber.im,
            "Bessel must not reprint first-order ZK (ΔIm k = {dk})"
        );
        let bessel_n =
            segment_wave(&state, 0.001, omega_narrow, LossModel::Bessel).expect("narrow");
        assert!(bessel_n.shear_number < MIN_SHEAR_NUMBER);
        assert!(bessel_n.wavenumber.im > 0.0);
        assert!(bessel_n.characteristic_impedance.re > 0.0);
        // Historical interpolation retained ONLY for this unchanged regression
        // comparison. It is not an analytic oracle or a production model.
        let area = core::f64::consts::PI * 1e-6;
        let rv = bessel_n.shear_number;
        let rt = rv * state.prandtl.sqrt();
        let z = C64::new(8.0*state.dynamic_viscosity/(area*1e-6),
            omega_narrow*4.0*state.density/(3.0*area));
        let cad = area/(state.density*state.sound_speed*state.sound_speed);
        let y = C64::new((state.gamma-1.0)*cad*omega_narrow*(rt*rt/16.0).min(0.5),
            omega_narrow*cad*(1.0+(state.gamma-1.0)/(1.0+0.25*rt*rt)));
        let poiseuille = helmholtz_from_telegraph((z*y).sqrt());
        assert!(
            (bessel_n.wavenumber.im - poiseuille.im).abs()
                < 0.5 * poiseuille.im.max(1.0e-8),
            "narrow Bessel must sit near the Poiseuille floor"
        );
    }

    /// G2: finite-rv corrections, derived by dividing the defining J series.
    /// Put t=i*rv²/4. J0/(J0-2J1/ζ)=H(t)/t, with
    /// H=2+4t/3-t²/36+t³/270-7t⁴/12960+11t⁵/136080+... .
    /// The leading limits alone are NOT accurate to 1e-10 at rv=.1.
    /// Coefficient majorants |H_n|<4 give R/Rp remainder <=rv^12/2048
    /// and L/L0 remainder <=rv^12/1024 (times 1/(1-rv^4/16)).
    /// |F_n|<=2^n bounds the thermal tail by rt^12/(64*(1-rt^4/4)).
    /// These follow from the positive factorial-coefficient majorants of
    /// J0 and J0-2J1/ζ; all denominator bounds are positive for rv<=.1.
    #[test]
    fn bessel_small_rv_series_matches_poiseuille_limit() {
        let start=std::time::Instant::now();
        let gas=air();
        let a=0.001;
        let area=core::f64::consts::PI*a*a;
        let rp=8.0*gas.dynamic_viscosity/(area*a*a);
        let l0=gas.density/area;
        let cad=area/(gas.density*gas.sound_speed*gas.sound_speed);
        for rv in [1e-3_f64,1e-2,0.1] {
            let omega=rv*rv*gas.dynamic_viscosity/(gas.density*a*a);
            let (z,y,_)=bessel_telegraph_pair(&gas,a,omega).unwrap();
            let rv4=det::powi(rv,4);
            let rv8=rv4*rv4;
            let rt=rv*det::sqrt(gas.prandtl);
            let rt4=det::powi(rt,4);
            let r=1.0+rv4/1152.0-7.0*rv8/6635520.0;
            let l=4.0/3.0-rv4/4320.0+11.0*rv8/34836480.0;
            let c=gas.gamma+(gas.gamma-1.0)*(-rt4/48.0+19.0*rt4*rt4/30720.0);
            let er=(z.re/rp-r).abs();
            let el=(z.im/(omega*l0)-l).abs();
            let ec=(y.im/(omega*cad)-c).abs();
            assert!(er/r<1e-10 && el/l<1e-10 && ec/c<1e-10, "rv={rv}, R={er} L={el} C={ec}");
            let round=5e-14;
            assert!(er<=det::powi(rv,12)/(2048.0*(1.0-rv4/16.0))+round);
            assert!(el<=det::powi(rv,12)/(1024.0*(1.0-rv4/16.0))+round);
            assert!(ec<=(gas.gamma-1.0)*det::powi(rt,12)/(64.0*(1.0-rt4/4.0))+round);
            assert!(z.re>0.0 && z.im>0.0 && y.re>0.0);
            println!("{{\"case\":\"bessel_small_rv_series_matches_poiseuille_limit\",\"inputs\":\"analytic cylindrical Bessel series\",\"rung\":{rv:e},\"axis\":\"shear\",\"observed\":[{er:e},{el:e},{ec:e}],\"oracle\":\"derived finite-rv R/L/C series with remainder bounds\",\"tol\":1e-10,\"verdict\":\"pass\",\"elapsed_ms\":{}}}",start.elapsed().as_millis());
        }
    }

    /// G0: invalid physical inputs refuse at their named boundary.
    #[test]
    fn bessel_refuses_instead_of_falling_back() {
        let gas=air();
        for radius in [0.0,f64::NAN] {
            assert!(matches!(segment_wave(&gas,radius,1.0,LossModel::Bessel),Err(DuctError::BadParameter { .. })));
        }
        assert!(matches!(segment_wave(&gas,0.001,0.0,LossModel::Bessel),Err(DuctError::BadParameter { .. })));
        let mut bad=gas;bad.dynamic_viscosity=f64::NAN;
        assert!(bessel_wave(&bad,0.001,1.0).is_err());
        assert!(chimney_series(&bad,0.001,0.01,1.0,LossModel::Bessel).is_err());
        assert!(chimney_thermal_g(&bad,0.001,1e-9,1.0,LossModel::Bessel).is_err());
    }

    /// G2/G3: narrow taper uses the exact Bessel pair throughout a slice ladder.
    /// This is the existing local spherical-wave discretization, not 3-D proof.
    #[test]
    fn narrow_cone_bessel_no_fallback() {
        let start=std::time::Instant::now();
        let gas=air();
        let omega=core::f64::consts::TAU*50.0;
        let mut values=Vec::new();
        for n in [12,24,48,96] {
            let mut m=[C64::ONE,C64::ZERO,C64::ZERO,C64::ONE];
            for i in 0..n {
                let ra=0.0005+0.0015*f64::from(i)/f64::from(n);
                let rb=0.0005+0.0015*f64::from(i+1)/f64::from(n);
                let wave=segment_wave(&gas,f64::midpoint(ra,rb),omega,LossModel::Bessel).unwrap();
                assert!(wave.shear_number<MIN_SHEAR_NUMBER);
                let cell=Segment::Cone {inlet_radius:ra,outlet_radius:rb,length:0.1/f64::from(n)};
                m=mul2(m,segment_matrix(&cell,&wave).unwrap());
            }
            values.push(m);
        }
        let limit=values[3][0];
        let errors:Vec<f64>=values[..3].iter().map(|m|(m[0]-limit).abs()/limit.abs()).collect();
        assert!(errors[2]>0.0 && errors[2]<errors[1] && errors[1]<errors[0]);
        assert!(errors[2]<0.01);
        let order=det::ln(errors[0]/errors[2])/det::ln(4.0);
        assert!((1.5..3.0).contains(&order),"midpoint spherical-slice order {order}, errors {errors:?}");
        for (n,err) in [12,24,48].into_iter().zip(errors) {
            println!("{{\"case\":\"narrow_cone_bessel_no_fallback\",\"inputs\":\"analytic 0.5..2mm cone, 50Hz, length 0.1m\",\"axis\":\"slices\",\"rung\":{n},\"observed\":{err:e},\"oracle\":\"96-slice A coefficient\",\"order\":{order},\"tol\":\"decreasing; order 1.5..3; final <1%\",\"verdict\":\"pass\",\"elapsed_ms\":{}}}",start.elapsed().as_millis());
        }
        // The former capped Auto path was exactly 12 slices here. Pin
        // that discretization explicitly now that Auto is uncapped.
        let (production,_)=cone_lossy_matrix_axis(0.0005,0.002,0.1,&gas,omega,LossModel::Bessel,None,ConeSlices::Fixed(12)).unwrap();
        assert!((production[0]-values[0][0]).abs()/production[0].abs()<1e-13);
    }

    #[test]
    fn bessel_closed_cylinder_rings_near_the_half_wave() {
        let state = air();
        let length = 0.34;
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.0075,
                length,
            }],
        };
        let f0 = state.sound_speed / (2.0 * length);
        let sweep = impedance_sweep(
            &duct,
            &state,
            2.0 * core::f64::consts::PI * 0.7 * f0,
            2.0 * core::f64::consts::PI * 1.3 * f0,
            800,
            LossModel::Bessel,
            Termination::Closed,
        )
        .expect("sweep");
        let peaks = impedance_peaks(&sweep);
        assert!(!peaks.is_empty(), "closed Bessel cylinder must ring");
        let f = sweep[peaks[0]].omega / (2.0 * core::f64::consts::PI);
        let rel = (f / f0 - 1.0).abs();
        assert!(
            rel < 0.08,
            "Bessel closed peak {f:.1} vs c/2L {f0:.1} (rel {rel:.3})"
        );
        assert!(sweep[peaks[0]].impedance.re >= -1.0e-9);
    }

    #[test]
    fn bessel_cone_is_spherical_not_a_mean_cylinder() {
        let state = air();
        let omega = 2.0 * core::f64::consts::PI * 400.0;
        let cone = Duct {
            segments: vec![Segment::Cone {
                inlet_radius: 0.006,
                outlet_radius: 0.018,
                length: 0.34,
            }],
        };
        let cyl = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.012,
                length: 0.34,
            }],
        };
        let z_cone = input_impedance(&cone, &state, omega, LossModel::Bessel, Termination::Closed)
            .expect("cone");
        let z_cyl = input_impedance(&cyl, &state, omega, LossModel::Bessel, Termination::Closed)
            .expect("cyl");
        assert!(z_cone.impedance.re >= -1.0e-9);
        assert!(
            z_cyl.impedance.re >= -1.0e-9,
            "closed Bessel cylinder must be passive ({:?})",
            z_cyl.impedance
        );
        assert!(
            (z_cone.impedance - z_cyl.impedance).abs() > 1.0e-3 * z_cyl.impedance.abs().max(1.0),
            "spherical-wave Bessel cone must not reprint the mean cylinder"
        );
    }

    #[test]
    fn cone_losses_use_local_radius_not_the_mean() {
        let state = air();
        let omega = 2.0 * core::f64::consts::PI * 400.0;
        let cone = Segment::Cone {
            inlet_radius: 0.002,
            outlet_radius: 0.016,
            length: 0.30,
        };
        let duct = Duct {
            segments: vec![cone.clone()],
        };
        let z_local = input_impedance(&duct, &state, omega, LossModel::Bessel, Termination::Closed)
            .expect("local")
            .impedance;
        let wave = segment_wave(
            &state,
            f64::midpoint(0.002, 0.016),
            omega,
            LossModel::Bessel,
        )
        .expect("mean wave");
        let m = segment_matrix(&cone, &wave).expect("mean M");
        let z_mean = m[0] * m[2].recip();
        assert!(
            (z_local - z_mean).abs() > 1.0e-3 * z_mean.abs().max(1.0),
            "lossy cone must not reprint the mean-radius 2-port ({z_local:?} vs {z_mean:?})"
        );
        assert!(z_local.re >= -1.0e-9);
        let z_ll = input_impedance(
            &duct,
            &state,
            omega,
            LossModel::Lossless,
            Termination::Closed,
        )
        .expect("ll")
        .impedance;
        let wave_ll = segment_wave(
            &state,
            f64::midpoint(0.002, 0.016),
            omega,
            LossModel::Lossless,
        )
        .expect("ll wave");
        let m_ll = segment_matrix(&cone, &wave_ll).expect("ll M");
        let z_ll_mean = m_ll[0] * m_ll[2].recip();
        assert!(
            (z_ll - z_ll_mean).abs() < 1.0e-9 * z_ll_mean.abs().max(1.0),
            "lossless cone must stay the exact spherical 2-port"
        );
    }

    #[test]
    fn flanged_piston_lifts_the_ka_ceiling() {
        let state = air();
        let radius = 0.05;
        let omega = 2.0 * core::f64::consts::PI * 2_000.0;
        let ka = omega / state.sound_speed * radius;
        assert!(ka > 1.0, "fixture must sit above the compact-fit ceiling");
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius,
                length: 0.20,
            }],
        };
        assert!(
            input_impedance(
                &duct,
                &state,
                omega,
                LossModel::Lossless,
                Termination::UnflangedOpen
            )
            .is_err(),
            "unflanged must still refuse ka > 1"
        );
        let z = input_impedance(
            &duct,
            &state,
            omega,
            LossModel::Lossless,
            Termination::FlangedOpen,
        )
        .expect("flanged piston")
        .impedance;
        assert!(
            z.re > 0.0 && z.re.is_finite() && z.im.is_finite(),
            "Rayleigh piston must stay passive above ka = 1 ({z:?})"
        );
    }

    #[test]
    fn lossless_cylinder_matches_closed_forms() {
        // Under e^{-i omega t}: closed pipe Z_in = +i Zc cot(kL),
        // ideal-open pipe Z_in = -i Zc tan(kL) — both exact, computed
        // in-test from the scalar formulas, arbitrating the numeric
        // basis construction to near machine precision.
        let state = air();
        let (radius, length) = (0.0075, 0.5);
        let duct = Duct {
            segments: vec![Segment::Cylinder { radius, length }],
        };
        let zc = state.density * state.sound_speed / (core::f64::consts::PI * radius * radius);
        for &f in &[80.0, 233.0, 617.0, 1201.0] {
            let omega = 2.0 * core::f64::consts::PI * f;
            let k = omega / state.sound_speed;
            let closed = input_impedance(
                &duct,
                &state,
                omega,
                LossModel::Lossless,
                Termination::Closed,
            )
            .expect("closed");
            let expected = C64::new(0.0, zc * cot(k * length));
            assert!(
                (closed.impedance - expected).abs() < 1e-9 * expected.abs().max(zc),
                "closed at {f} Hz: {:?} vs {expected:?}",
                closed.impedance
            );
            assert_eq!(
                closed.u_mouth_over_u_in,
                C64::ZERO,
                "closed termination has zero mouth flow"
            );
            assert_eq!(closed.p_mouth_over_u_in, C64::ZERO);
            let open = input_impedance(
                &duct,
                &state,
                omega,
                LossModel::Lossless,
                Termination::IdealOpen,
            )
            .expect("open");
            let expected = C64::new(0.0, -zc * det::sin(k * length) / det::cos(k * length));
            assert!(
                (open.impedance - expected).abs() < 1e-9 * expected.abs().max(zc),
                "open at {f} Hz: {:?} vs {expected:?}",
                open.impedance
            );
            assert!(
                open.u_mouth_over_u_in.abs() > 0.0,
                "ideal-open mouth flow ratio must be live"
            );
            assert_eq!(
                open.p_mouth_over_u_in,
                C64::ZERO,
                "ideal-open Z_L = 0 so mouth pressure vanishes"
            );
        }
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"lossless-cylinder-closed-forms\",\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn quarter_wave_peaks_carry_the_end_correction() {
        use core::fmt::Write as _;
        // Two separated claims (first run conflated them): (a) the
        // LOSSLESS peak ladder of an unflanged open pipe lands on
        // f_n = (2n - 1) c / (4 (L + 0.6133 a)) — the end correction
        // lives in the radiation load; (b) the VISCOTHERMAL ladder
        // sits below it by the independently computed dispersion
        // deficit delta = (1 + (gamma-1)/sqrt(Pr))/(sqrt2 rv) (measured
        // 1.62% at this bore/frequency vs 1.66% predicted — the first
        // executed run flagged exactly this).
        let state = air();
        let (radius, length) = (0.0075, 0.5);
        let duct = Duct {
            segments: vec![Segment::Cylinder { radius, length }],
        };
        let l_eff = length + 0.6133 * radius;
        let f_base = state.sound_speed / (4.0 * l_eff);
        let run = |loss: LossModel| -> Vec<f64> {
            let sweep = impedance_sweep(
                &duct,
                &state,
                2.0 * core::f64::consts::PI * 0.3 * f_base,
                2.0 * core::f64::consts::PI * 5.6 * f_base,
                12_000,
                loss,
                Termination::UnflangedOpen,
            )
            .expect("sweep");
            impedance_peaks(&sweep)
                .iter()
                .map(|&i| sweep[i].omega / (2.0 * core::f64::consts::PI))
                .collect()
        };
        let lossless = run(LossModel::Lossless);
        let lossy = run(LossModel::WideTube);
        assert!(lossless.len() >= 3 && lossy.len() >= 3);
        let mut rows = String::new();
        for n in 0..3 {
            let f_pred = (2.0 * n as f64 + 1.0) * f_base;
            let rel = (lossless[n] / f_pred - 1.0).abs();
            // The 0.6133a fit itself is weakly ka-dependent; 0.5% holds
            // through the third peak on this bore.
            assert!(
                rel < 5e-3,
                "lossless peak {n}: {:.2} Hz vs corrected {f_pred:.2} Hz (rel {rel:.4})",
                lossless[n]
            );
            // Viscothermal deficit vs the independent dispersion
            // formula at the peak frequency.
            let omega = 2.0 * core::f64::consts::PI * lossless[n];
            let rv = radius * (state.density * omega / state.dynamic_viscosity).sqrt();
            let delta = (1.0 + (state.gamma - 1.0) / state.prandtl.sqrt())
                / (core::f64::consts::SQRT_2 * rv);
            let measured_deficit = (lossless[n] - lossy[n]) / lossless[n];
            let ratio = measured_deficit / (delta / (1.0 + delta));
            assert!(
                (0.8..1.2).contains(&ratio),
                "peak {n} dispersion deficit {measured_deficit:.4} vs predicted {:.4}",
                delta / (1.0 + delta)
            );
            write!(
                rows,
                "{}{{\"n\":{n},\"lossless\":{:.2},\"lossy\":{:.2},\"deficit_ratio\":{ratio:.3}}}",
                if n == 0 { "" } else { "," },
                lossless[n],
                lossy[n]
            )
            .expect("write");
        }
        // The corrected and UNcorrected ladders stay distinguishable.
        let f_uncorrected = state.sound_speed / (4.0 * length);
        assert!(
            (lossless[0] / f_uncorrected - 1.0).abs() > 5e-3,
            "end correction must be observable against the geometric length"
        );
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"quarter-wave-end-correction\",\"rows\":[{rows}],\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn cone_matrix_oracles() {
        // Four independent pins on the numerically-built cone 2-port:
        // (1) near-zero taper reproduces the cylinder matrix, (2) the
        // (p, U) determinant is exactly 1 (constant-Wronskian result:
        // r proportional to apex distance makes S/x^2 constant),
        // (3) two half-cones compose into the full cone, (4) a
        // near-complete closed-open cone resonates at ALL harmonics
        // n c / (2 L_apex) — the classic conical-bore result.
        let state = air();
        let omega = 2.0 * core::f64::consts::PI * 400.0;
        let wave_cyl = segment_wave(&state, 0.01, omega, LossModel::Lossless).expect("wave");
        // (1) tiny taper vs cylinder.
        let cone = Segment::Cone {
            inlet_radius: 0.01,
            outlet_radius: 0.01 * (1.0 + 1e-6),
            length: 0.3,
        };
        let cyl = Segment::Cylinder {
            radius: 0.01,
            length: 0.3,
        };
        let m_cone = segment_matrix(&cone, &wave_cyl).expect("cone");
        let m_cyl = segment_matrix(&cyl, &wave_cyl).expect("cyl");
        for i in 0..4 {
            assert!(
                (m_cone[i] - m_cyl[i]).abs() < 1e-4 * m_cyl[i].abs().max(1e-6),
                "cylinder limit entry {i}: {:?} vs {:?}",
                m_cone[i],
                m_cyl[i]
            );
        }
        // (2) det = 1 for both segment kinds.
        for m in [&m_cone, &m_cyl] {
            let det_m = m[0] * m[3] - m[1] * m[2];
            assert!(
                (det_m - C64::ONE).abs() < 1e-10,
                "2-port determinant must be 1: {det_m:?}"
            );
        }
        // (3) composition exactness: half . half = whole.
        let whole = Segment::Cone {
            inlet_radius: 0.005,
            outlet_radius: 0.02,
            length: 0.4,
        };
        let first = Segment::Cone {
            inlet_radius: 0.005,
            outlet_radius: 0.0125,
            length: 0.2,
        };
        let second = Segment::Cone {
            inlet_radius: 0.0125,
            outlet_radius: 0.02,
            length: 0.2,
        };
        let wave_mean = segment_wave(&state, 0.0125, omega, LossModel::Lossless).expect("wave");
        let m_whole = segment_matrix(&whole, &wave_mean).expect("whole");
        let m_first = segment_matrix(&first, &wave_mean).expect("first");
        let m_second = segment_matrix(&second, &wave_mean).expect("second");
        let mut prod = [C64::ZERO; 4];
        for row in 0..2 {
            for col in 0..2 {
                prod[row * 2 + col] =
                    m_first[row * 2] * m_second[col] + m_first[row * 2 + 1] * m_second[2 + col];
            }
        }
        for i in 0..4 {
            assert!(
                (prod[i] - m_whole[i]).abs() < 1e-9 * m_whole[i].abs().max(1e-9),
                "composition entry {i}: {:?} vs {:?}",
                prod[i],
                m_whole[i]
            );
        }
        // (4) near-complete cone: harmonics at n c / (2 L_apex).
        let (r1, r2, length) = (0.001, 0.02, 0.5);
        let l_apex = length + r1 * length / (r2 - r1);
        let duct = Duct {
            segments: vec![Segment::Cone {
                inlet_radius: r1,
                outlet_radius: r2,
                length,
            }],
        };
        let f_base = state.sound_speed / (2.0 * l_apex);
        let sweep = impedance_sweep(
            &duct,
            &state,
            2.0 * core::f64::consts::PI * 0.5 * f_base,
            2.0 * core::f64::consts::PI * 3.6 * f_base,
            8000,
            LossModel::Lossless,
            Termination::IdealOpen,
        )
        .expect("sweep");
        let peaks = impedance_peaks(&sweep);
        assert!(peaks.len() >= 3, "need three cone harmonics");
        for (n, &idx) in peaks.iter().take(3).enumerate() {
            let f_peak = sweep[idx].omega / (2.0 * core::f64::consts::PI);
            let f_pred = (n as f64 + 1.0) * f_base;
            let rel = (f_peak / f_pred - 1.0).abs();
            assert!(
                rel < 0.03,
                "cone harmonic {n}: {f_peak:.1} vs {f_pred:.1} (rel {rel:.4})"
            );
        }
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"cone-oracles\",\"l_apex\":{l_apex:.4},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn resonance_q_matches_kirchhoff_wall_losses() {
        // INDEPENDENT loss oracle: for a closed cylinder the |Z_in|
        // resonance at k L = pi has quality factor Q = k/(2 alpha) with
        // alpha the Kirchhoff wall-loss coefficient. The test measures
        // Q from half-power bandwidth of the full TMM sweep and
        // compares against alpha computed from the CLOSED-FORM
        // nu-based expression — different arithmetic all the way down
        // from the implementation's shear-number form.
        let state = air();
        let (radius, length) = (0.0075, 0.5);
        let duct = Duct {
            segments: vec![Segment::Cylinder { radius, length }],
        };
        let f0 = state.sound_speed / (2.0 * length);
        let lo = 2.0 * core::f64::consts::PI * 0.90 * f0;
        let hi = 2.0 * core::f64::consts::PI * 1.10 * f0;
        let sweep = impedance_sweep(
            &duct,
            &state,
            lo,
            hi,
            20_000,
            LossModel::WideTube,
            Termination::Closed,
        )
        .expect("sweep");
        let peaks = impedance_peaks(&sweep);
        assert_eq!(peaks.len(), 1, "one resonance in the window");
        let peak = peaks[0];
        let z_peak = sweep[peak].impedance.abs();
        let half = z_peak / core::f64::consts::SQRT_2;
        let mut i_lo = peak;
        while i_lo > 0 && sweep[i_lo].impedance.abs() > half {
            i_lo -= 1;
        }
        let mut i_hi = peak;
        while i_hi + 1 < sweep.len() && sweep[i_hi].impedance.abs() > half {
            i_hi += 1;
        }
        assert!(i_lo > 0 && i_hi + 1 < sweep.len(), "band inside window");
        let q_measured = sweep[peak].omega / (sweep[i_hi].omega - sweep[i_lo].omega);
        // Closed-form Kirchhoff alpha at the peak frequency.
        let omega = sweep[peak].omega;
        let nu = state.dynamic_viscosity / state.density;
        let alpha = (nu * omega / 2.0).sqrt() / (radius * state.sound_speed)
            * (1.0 + (state.gamma - 1.0) / state.prandtl.sqrt());
        let q_theory = (omega / state.sound_speed) / (2.0 * alpha);
        let rel = (q_measured / q_theory - 1.0).abs();
        assert!(
            rel < 0.03,
            "Q: measured {q_measured:.1} vs Kirchhoff {q_theory:.1} (rel {rel:.4})"
        );
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"kirchhoff-q\",\"q_measured\":{q_measured:.1},\"q_theory\":{q_theory:.1},\"rel\":{rel:.4},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn passivity_flattening_and_thermal_share() {
        // Sign pins: (a) Re Z_in >= 0 across the band for a radiating
        // viscothermal duct (a wrong eps sign pumps energy), (b) lossy
        // peaks sit BELOW their lossless counterparts (phase velocity
        // deficit), (c) the thermal loss share for air is the
        // documented ~47% on top of viscous — a dropped thermal term
        // fails loudly.
        let state = air();
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.0075,
                length: 0.5,
            }],
        };
        let lo = 2.0 * core::f64::consts::PI * 60.0;
        let hi = 2.0 * core::f64::consts::PI * 1500.0;
        let lossy = impedance_sweep(
            &duct,
            &state,
            lo,
            hi,
            4000,
            LossModel::WideTube,
            Termination::UnflangedOpen,
        )
        .expect("lossy");
        for r in &lossy {
            assert!(
                r.impedance.re >= -1e-9,
                "passivity violated at omega {}: {:?}",
                r.omega,
                r.impedance
            );
        }
        let lossless = impedance_sweep(
            &duct,
            &state,
            lo,
            hi,
            4000,
            LossModel::Lossless,
            Termination::UnflangedOpen,
        )
        .expect("lossless");
        let p_lossy = impedance_peaks(&lossy);
        let p_lossless = impedance_peaks(&lossless);
        assert!(!p_lossy.is_empty() && p_lossy.len() == p_lossless.len());
        for (a, b) in p_lossy.iter().zip(p_lossless.iter()) {
            assert!(
                lossy[*a].omega < lossless[*b].omega,
                "viscothermal peaks must flatten below lossless"
            );
        }
        // Thermal share.
        let omega = 2.0 * core::f64::consts::PI * 500.0;
        let wave = segment_wave(&state, 0.0075, omega, LossModel::WideTube).expect("wave");
        let k0 = omega / state.sound_speed;
        let viscous_only = k0 / (core::f64::consts::SQRT_2 * wave.shear_number);
        let ratio = wave.wavenumber.im / viscous_only;
        assert!(
            (1.40..1.55).contains(&ratio),
            "thermal share for air must be ~1.47x viscous: {ratio:.3}"
        );
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"passivity-flattening-thermal\",\"thermal_ratio\":{ratio:.3},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn hot_duct_scales_with_the_independent_sqrt_t_law() {
        // Doctrine arm: the same duct at 700 K — every lossless
        // resonance scales by sqrt(700/293.15), pinned against the
        // independently computed constant (not against the gas module).
        let cold = air();
        let hot = GasState::try_new(&GasSpec::dry_air_ussa1976(), 700.0, 101_325.0).expect("hot");
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.0075,
                length: 0.5,
            }],
        };
        let peak_f = |state: &GasState| -> f64 {
            let f0 = state.sound_speed / (2.0 * 0.5);
            let sweep = impedance_sweep(
                &duct,
                state,
                2.0 * core::f64::consts::PI * 0.8 * f0,
                2.0 * core::f64::consts::PI * 1.2 * f0,
                8000,
                LossModel::Lossless,
                Termination::Closed,
            )
            .expect("sweep");
            let peaks = impedance_peaks(&sweep);
            sweep[peaks[0]].omega
        };
        let ratio = peak_f(&hot) / peak_f(&cold);
        let expected = (700.0f64 / 293.15).sqrt();
        assert!(
            (ratio - expected).abs() < 2e-4 * expected,
            "hot/cold resonance ratio {ratio:.5} vs independent sqrt(T) {expected:.5}"
        );
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"hot-duct-sqrt-t\",\"ratio\":{ratio:.5},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn named_refusals_fire_and_repeats_are_bitwise() {
        let state = air();
        // Narrow tube at low frequency: rv below the wide-tube floor.
        let narrow = segment_wave(
            &state,
            5e-4,
            2.0 * core::f64::consts::PI * 50.0,
            LossModel::WideTube,
        )
        .unwrap_err();
        assert!(narrow.to_string().contains("FS-DUCT-TOO-NARROW"));
        // Radiation fit ceiling.
        let fat = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.05,
                length: 0.3,
            }],
        };
        let err = input_impedance(
            &fat,
            &state,
            2.0 * core::f64::consts::PI * 2000.0,
            LossModel::Lossless,
            Termination::UnflangedOpen,
        )
        .unwrap_err();
        assert!(err.to_string().contains("FS-DUCT-RADIATION-KA"));
        // D3: the refusal names the unflanged ceiling (1) and carries it.
        assert!(matches!(err, DuctError::RadiationKaTooLarge { ceiling, .. } if ceiling == MAX_RADIATION_KA), "{err:?}");
        assert!(err.to_string().contains("ceiling 1 "), "{err}");
        assert!(matches!(
            input_impedance(
                &Duct { segments: vec![] },
                &state,
                1000.0,
                LossModel::Lossless,
                Termination::Closed
            ),
            Err(DuctError::EmptyDuct)
        ));
        assert!(matches!(
            input_impedance(
                &Duct {
                    segments: vec![Segment::Cylinder {
                        radius: -1.0,
                        length: 0.1
                    }]
                },
                &state,
                1000.0,
                LossModel::Lossless,
                Termination::Closed
            ),
            Err(DuctError::BadParameter { .. })
        ));
        // Bitwise determinism.
        let duct = Duct {
            segments: vec![
                Segment::Cylinder {
                    radius: 0.0075,
                    length: 0.3,
                },
                Segment::Cone {
                    inlet_radius: 0.0075,
                    outlet_radius: 0.02,
                    length: 0.15,
                },
            ],
        };
        let omega = 2.0 * core::f64::consts::PI * 440.0;
        let a = input_impedance(
            &duct,
            &state,
            omega,
            LossModel::WideTube,
            Termination::UnflangedOpen,
        )
        .expect("a");
        let b = input_impedance(
            &duct,
            &state,
            omega,
            LossModel::WideTube,
            Termination::UnflangedOpen,
        )
        .expect("b");
        assert_eq!(a.impedance.re.to_bits(), b.impedance.re.to_bits());
        assert_eq!(a.impedance.im.to_bits(), b.impedance.im.to_bits());
    }
}

#[cfg(test)]
mod review_regressions {
    use super::*;
    use fs_material::gas::{GasSpec, GasState};

    fn air() -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air")
    }

    #[test]
    fn zc_and_k_match_the_independent_sqrt_route() {
        // REVIEW FINDING (executed): every mutation of the eps_z
        // impedance correction survived the physics oracles — the
        // Zc correction was observationally decorative. This oracle
        // pins BOTH k and Zc through the independent transmission-line
        // route: series impedance with the viscous boundary-layer
        // fraction F_v = sqrt2 (1+i)/rv, shunt admittance with the
        // thermal fraction F_t = F_v / sqrt(Pr), then
        // k_ref = -i sqrt(Zs Yp), z_ref = sqrt(Zs / Yp) via COMPLEX
        // SQUARE ROOTS — different algebra and arithmetic from the
        // implementation's first-order eps form. Agreement must be
        // second-order small; the zeroed / conjugated / thermal-flipped
        // eps_z mutants sit far outside the band.
        let state = air();
        for &(radius, f) in &[(0.0075f64, 200.0f64), (0.0075, 1000.0), (0.02, 500.0)] {
            let omega = 2.0 * core::f64::consts::PI * f;
            let wave = segment_wave(&state, radius, omega, LossModel::WideTube).expect("wave");
            let area = core::f64::consts::PI * radius * radius;
            let rv = wave.shear_number;
            let f_v = C64::new(1.0, 1.0).scale(core::f64::consts::SQRT_2 / rv);
            let f_t = f_v.scale(1.0 / state.prandtl.sqrt());
            // Zs = (i omega rho / S)(1 + F_v);
            // Yp = (i omega S / rho c^2)(1 + (gamma - 1) F_t).
            let i_omega = C64::new(0.0, omega);
            let zs = i_omega.scale(state.density / area) * (C64::ONE + f_v);
            let yp = i_omega.scale(area / (state.density * state.sound_speed * state.sound_speed))
                * (C64::ONE + f_t.scale(state.gamma - 1.0));
            // k = -i sqrt(Zs Yp) with the PHYSICAL branch selected
            // explicitly (Zs Yp sits just below the negative real
            // axis, so the principal square root can land on either
            // side): pick Re k > 0 (forward propagation), and for the
            // impedance pick Re Z > 0 (passive).
            let mut k_ref = C64::new(0.0, -1.0) * (zs * yp).sqrt();
            if k_ref.re < 0.0 {
                k_ref = k_ref.scale(-1.0);
            }
            let mut z_ref = (zs * yp.recip()).sqrt();
            if z_ref.re < 0.0 {
                z_ref = z_ref.scale(-1.0);
            }
            let eps = 1.0 / (core::f64::consts::SQRT_2 * rv);
            // First-order forms differ from the sqrt route at O(eps^2).
            let tol = 6.0 * eps * eps;
            let k_rel = (wave.wavenumber - k_ref).abs() / k_ref.abs();
            let z_rel = (wave.characteristic_impedance - z_ref).abs() / z_ref.abs();
            assert!(
                k_rel < tol,
                "k vs sqrt route at r={radius}, f={f}: rel {k_rel:.3e} (tol {tol:.3e})"
            );
            assert!(
                z_rel < tol,
                "Zc vs sqrt route at r={radius}, f={f}: rel {z_rel:.3e} (tol {tol:.3e})"
            );
            // The review's surviving mutants must violate the band:
            // zeroed eps_z, conjugated eps_z, thermal-flipped eps_z.
            let z0 = state.density * state.sound_speed / area;
            let thermal = (state.gamma - 1.0) / state.prandtl.sqrt();
            let scale = 1.0 / (core::f64::consts::SQRT_2 * rv);
            let mutants = [
                C64::from_re(z0),
                (C64::ONE + C64::new(1.0, -1.0).scale(scale * (1.0 - thermal))).scale(z0),
                (C64::ONE + C64::new(1.0, 1.0).scale(scale * (1.0 + thermal))).scale(z0),
            ];
            for (idx, mutant) in mutants.iter().enumerate() {
                let rel = (*mutant - z_ref).abs() / z_ref.abs();
                assert!(
                    rel > tol,
                    "eps_z mutant {idx} must sit outside the sqrt-route band: {rel:.3e}"
                );
            }
        }
        println!("{{\"suite\":\"fs-duct\",\"case\":\"zc-sqrt-route-pin\",\"verdict\":\"pass\"}}");
    }

    #[test]
    fn contracting_cones_are_correct_not_just_claimed() {
        // REVIEW FINDING: contracting cones (negative taper, negative
        // apex coordinate) were handled by the algebra but never
        // tested. Two pins: (a) port reversal — the contracting cone's
        // 2-port equals the expanding cone's with A/D swapped
        // ([[D, B], [C, A]] for a reciprocal det-1 2-port), (b) a
        // CLOSED contracting cone at low frequency matches the lumped
        // cavity-compliance impedance Z = rho c^2 / (-i omega V) with
        // V the frustum volume.
        let state = air();
        let omega = 2.0 * core::f64::consts::PI * 300.0;
        let wave = segment_wave(&state, 0.015, omega, LossModel::Lossless).expect("wave");
        let expanding = Segment::Cone {
            inlet_radius: 0.01,
            outlet_radius: 0.02,
            length: 0.2,
        };
        let contracting = Segment::Cone {
            inlet_radius: 0.02,
            outlet_radius: 0.01,
            length: 0.2,
        };
        let me = segment_matrix(&expanding, &wave).expect("expanding");
        let mc = segment_matrix(&contracting, &wave).expect("contracting");
        // Port reversal of a det-1 2-port swaps the diagonal.
        let expected = [me[3], me[1], me[2], me[0]];
        for i in 0..4 {
            assert!(
                (mc[i] - expected[i]).abs() < 1e-10 * expected[i].abs().max(1e-9),
                "port-reversal entry {i}: {:?} vs {:?}",
                mc[i],
                expected[i]
            );
        }
        // Lumped compliance limit at 20 Hz.
        let (r1, r2, length) = (0.02, 0.01, 0.2);
        let duct = Duct {
            segments: vec![Segment::Cone {
                inlet_radius: r1,
                outlet_radius: r2,
                length,
            }],
        };
        let omega_low = 2.0 * core::f64::consts::PI * 20.0;
        let z = input_impedance(
            &duct,
            &state,
            omega_low,
            LossModel::Lossless,
            Termination::Closed,
        )
        .expect("closed cone")
        .impedance;
        let volume = core::f64::consts::PI * length / 3.0 * (r1 * r1 + r1 * r2 + r2 * r2);
        // Z = rho c^2/(-i omega V) = +i rho c^2/(omega V).
        let z_expected = C64::new(
            0.0,
            state.density * state.sound_speed * state.sound_speed / (omega_low * volume),
        );
        let rel = (z - z_expected).abs() / z_expected.abs();
        assert!(
            rel < 2e-3,
            "closed contracting cone must reduce to cavity compliance: {z:?} vs {z_expected:?} \
             (rel {rel:.2e})"
        );
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"contracting-cone-pins\",\"compliance_rel\":{rel:.2e},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn flanged_ladder_carries_the_0p8216_correction() {
        // REVIEW FINDING: the flanged termination had zero executable
        // backing. Same lossless quarter-wave pattern as the unflanged
        // test, on the 0.8216 a corrected length — and the two ladders
        // must be mutually distinguishable.
        let state = air();
        let (radius, length) = (0.0075, 0.5);
        let duct = Duct {
            segments: vec![Segment::Cylinder { radius, length }],
        };
        let run = |termination: Termination| -> f64 {
            let l_eff = match termination {
                Termination::FlangedOpen => length + 0.8216 * radius,
                _ => length + 0.6133 * radius,
            };
            let f_base = state.sound_speed / (4.0 * l_eff);
            let sweep = impedance_sweep(
                &duct,
                &state,
                2.0 * core::f64::consts::PI * 0.5 * f_base,
                2.0 * core::f64::consts::PI * 1.5 * f_base,
                8000,
                LossModel::Lossless,
                termination,
            )
            .expect("sweep");
            let peaks = impedance_peaks(&sweep);
            sweep[peaks[0]].omega / (2.0 * core::f64::consts::PI)
        };
        let f_flanged = run(Termination::FlangedOpen);
        let f_pred = state.sound_speed / (4.0 * (length + 0.8216 * radius));
        let rel = (f_flanged / f_pred - 1.0).abs();
        assert!(
            rel < 5e-3,
            "flanged peak {f_flanged:.2} vs corrected {f_pred:.2} (rel {rel:.4})"
        );
        let f_unflanged = run(Termination::UnflangedOpen);
        assert!(
            f_flanged < f_unflanged,
            "the larger flanged correction must sit lower: {f_flanged:.2} vs {f_unflanged:.2}"
        );
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"flanged-ladder\",\"f\":{f_flanged:.2},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn chained_halves_equal_the_whole_through_input_impedance() {
        // REVIEW FINDING: no end-to-end chain oracle. Two half
        // cylinders of the same radius must reproduce the single long
        // cylinder exactly (identical mean radius, so even the lossy
        // arm is exact).
        let state = air();
        let whole = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.0075,
                length: 0.5,
            }],
        };
        let halves = Duct {
            segments: vec![
                Segment::Cylinder {
                    radius: 0.0075,
                    length: 0.25,
                },
                Segment::Cylinder {
                    radius: 0.0075,
                    length: 0.25,
                },
            ],
        };
        for loss in [LossModel::Lossless, LossModel::WideTube] {
            for &f in &[150.0, 440.0, 900.0] {
                let omega = 2.0 * core::f64::consts::PI * f;
                let a = input_impedance(&whole, &state, omega, loss, Termination::UnflangedOpen)
                    .expect("whole")
                    .impedance;
                let b = input_impedance(&halves, &state, omega, loss, Termination::UnflangedOpen)
                    .expect("halves")
                    .impedance;
                assert!(
                    (a - b).abs() < 1e-10 * a.abs(),
                    "chain exactness at {f} Hz ({loss:?}): {a:?} vs {b:?}"
                );
            }
        }
        println!("{{\"suite\":\"fs-duct\",\"case\":\"chain-exactness\",\"verdict\":\"pass\"}}");
    }
}

#[cfg(test)]
mod tone_hole_tests {
    use fs_phs::side_hole_neck_length;

    use super::*;
    use fs_material::gas::{GasSpec, GasState};

    fn air20() -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air")
    }

    /// The Ernoult et al. 2021 four-hole cylinder (Acta Acustica 5:47,
    /// CC-BY 4.0, Table 1 caliper-measured geometry): main bore
    /// r = 2 mm, L = 287.5 mm; holes at 100/130/180/240 mm with radii
    /// 1.5/1.75/1.75/1.25 mm and chimney heights 1.7/1.3/1.5/1.4 mm.
    /// A FINGERING IS DATA: the instrument description composes the
    /// generic facility (program doctrine).
    fn ernoult_duct(states: [HoleState; 4]) -> Duct {
        let bore = 2.0e-3;
        let hole = |i: usize| -> Segment {
            let (r, h) = [
                (1.5e-3, 1.7e-3),
                (1.75e-3, 1.3e-3),
                (1.75e-3, 1.5e-3),
                (1.25e-3, 1.4e-3),
            ][i];
            Segment::ToneHole {
                hole_radius: r,
                chimney_height: h,
                bore_radius: bore,
                state: states[i],
            }
        };
        let cyl = |length: f64| Segment::Cylinder {
            radius: bore,
            length,
        };
        Duct {
            segments: vec![
                cyl(0.100),
                hole(0),
                cyl(0.030),
                hole(1),
                cyl(0.050),
                hole(2),
                cyl(0.060),
                hole(3),
                cyl(0.0475),
            ],
        }
    }

    fn first_peak_hz(duct: &Duct, lo_hz: f64, hi_hz: f64) -> f64 {
        let state = air20();
        let sweep = impedance_sweep(
            duct,
            &state,
            2.0 * core::f64::consts::PI * lo_hz,
            2.0 * core::f64::consts::PI * hi_hz,
            12_000,
            LossModel::WideTube,
            Termination::UnflangedOpen,
        )
        .expect("sweep");
        let peaks = impedance_peaks(&sweep);
        assert!(!peaks.is_empty(), "no peak in [{lo_hz}, {hi_hz}]");
        sweep[peaks[0]].omega / (2.0 * core::f64::consts::PI)
    }

    #[test]
    fn ernoult_2021_measured_fingering_ladder() {
        use core::fmt::Write as _;
        // VALIDATION AGAINST MEASURED DATA (the bead's final clause):
        // first impedance-peak frequencies of the five fingerings of
        // the Ernoult 2021 four-hole cylinder, measured by the paper's
        // two-microphone method with stated +-2 cent peak accuracy
        // (geometry from the CC-BY paper's Table 1; peak values
        // extracted from the openwind-published measured curves,
        // GPLv3, sessions Measure1-3 agree within ~3 Hz: 283/332/449/619/770 Hz).
        // Authored envelope: 30 cents. The old systematic -8..-20
        // cent flat bias was the isolated-disc inner length; Dalmont
        // matching on b/a removes it (xoxx sits at +0.3 cents, inside
        // the paper's ±2 cent peak accuracy). Do not require a flat
        // sign — that encoded the missing term.
        use HoleState::{Closed as X, Open as O};
        let cases: [([HoleState; 4], f64, &str); 5] = [
            ([X, X, X, X], 283.0, "xxxx"),
            ([X, X, X, O], 332.0, "xxxo"),
            ([X, X, O, X], 449.0, "xxox"),
            ([X, O, X, X], 619.0, "xoxx"),
            ([O, X, X, X], 770.0, "oxxx"),
        ];
        let mut rows = String::new();
        let mut previous = 0.0f64;
        for (i, (states, measured, name)) in cases.iter().enumerate() {
            let f = first_peak_hz(&ernoult_duct(*states), 150.0, 1000.0);
            let cents = 1200.0 * (f / measured).ln() / core::f64::consts::LN_2;
            assert!(
                cents.abs() < 30.0,
                "{name}: {f:.1} Hz vs measured {measured} Hz = {cents:+.0} cents"
            );
            assert!(
                cents.abs() < 10.0,
                "{name}: after Dalmont inner matching, peaks stay inside 10 cents ({cents:+.1})"
            );
            // Opening successive holes from the bell up must RAISE the
            // pitch monotonically — the fingering ladder is the
            // instrument-as-data doctrine test.
            assert!(
                f > previous,
                "fingering ladder must rise monotonically: {f:.1} after {previous:.1}"
            );
            previous = f;
            write!(
                rows,
                "{}{{\"fingering\":\"{name}\",\"model_hz\":{f:.1},\"measured_hz\":{measured},\"cents\":{cents:.0}}}",
                if i == 0 { "" } else { "," }
            )
            .expect("write");
        }
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"ernoult-2021-fingering-ladder\",\"citation\":\"Ernoult, Chabassier, Rodriguez, Humeau, Acta Acustica 5:47 (2021), CC-BY-4.0, Table 1; measured curves openwind (GPLv3)\",\"rows\":[{rows}],\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // one coherent algebra + contrast + refusal battery
    fn tone_hole_algebra_and_contrasts() {
        // (a) Exact-cascade pin: input_impedance through a hole equals
        // the hand-composed shunt cascade to 1e-12 — the T-junction
        // wiring cannot drift. (b) Opening a hole RAISES the first
        // resonance (shortens the bore). (c) A closed small hole is a
        // tiny perturbation. (d) Refusals: hole >= bore; high-ka
        // open hole uses the flanged piston (no compact-kb refuse).
        // ceiling. (e) Bitwise determinism.
        let state = air20();
        let omega = 2.0 * core::f64::consts::PI * 400.0;
        let bore = 7.5e-3;
        let up = Segment::Cylinder {
            radius: bore,
            length: 0.25,
        };
        let down = Segment::Cylinder {
            radius: bore,
            length: 0.25,
        };
        let hole = Segment::ToneHole {
            hole_radius: 3.0e-3,
            chimney_height: 2.0e-3,
            bore_radius: bore,
            state: HoleState::Open,
        };
        let with_hole = Duct {
            segments: vec![up.clone(), hole, down.clone()],
        };
        let z_full = input_impedance(
            &with_hole,
            &state,
            omega,
            LossModel::WideTube,
            Termination::UnflangedOpen,
        )
        .expect("with hole")
        .impedance;
        // Hand composition: Z_down through the downstream tube, then
        // parallel with the shunt, then back through the upstream tube.
        let z_down = input_impedance(
            &Duct {
                segments: vec![down.clone()],
            },
            &state,
            omega,
            LossModel::WideTube,
            Termination::UnflangedOpen,
        )
        .expect("down")
        .impedance;
        let shunt = tone_hole_shunt(
            &state,
            3.0e-3,
            2.0e-3,
            HoleState::Open,
            omega,
            LossModel::WideTube,
            bore,
        )
        .expect("shunt");
        let ts = side_hole_series_length(3.0e-3, bore);
        let zs = C64::new(
            0.0,
            -omega * state.density * ts / (core::f64::consts::PI * bore * bore),
        );
        let z_after = zs.scale(0.5) + z_down;
        let z_par = (z_after.recip() + shunt.recip()).recip();
        let z_at = zs.scale(0.5) + z_par;
        // Push the T-junction load through the upstream tube's 2-port.
        let wave = segment_wave(&state, bore, omega, LossModel::WideTube).expect("wave");
        let m = segment_matrix(&up, &wave).expect("matrix");
        let z_hand = (m[0] * z_at + m[1]) * (m[2] * z_at + m[3]).recip();
        assert!(
            (z_full - z_hand).abs() < 1e-12 * z_hand.abs(),
            "cascade algebra: {z_full:?} vs {z_hand:?}"
        );
        // (b) open vs closed contrast on the first peak.
        let peak = |hole_state: HoleState| -> f64 {
            let duct = Duct {
                segments: vec![
                    up.clone(),
                    Segment::ToneHole {
                        hole_radius: 3.0e-3,
                        chimney_height: 2.0e-3,
                        bore_radius: bore,
                        state: hole_state,
                    },
                    down.clone(),
                ],
            };
            first_peak_hz(&duct, 80.0, 400.0)
        };
        let f_open = peak(HoleState::Open);
        let f_closed = peak(HoleState::Closed);
        assert!(
            f_open > 1.15 * f_closed,
            "opening the hole must raise the resonance: {f_open:.1} vs {f_closed:.1}"
        );
        // (c) closed SMALL hole is a tiny perturbation vs no hole.
        let f_plain = first_peak_hz(
            &Duct {
                segments: vec![Segment::Cylinder {
                    radius: bore,
                    length: 0.5,
                }],
            },
            80.0,
            400.0,
        );
        let f_small_closed = {
            let duct = Duct {
                segments: vec![
                    up,
                    Segment::ToneHole {
                        hole_radius: 1.0e-3,
                        chimney_height: 1.0e-3,
                        bore_radius: bore,
                        state: HoleState::Closed,
                    },
                    down,
                ],
            };
            first_peak_hz(&duct, 80.0, 400.0)
        };
        assert!(
            (f_small_closed / f_plain - 1.0).abs() < 5e-3,
            "a closed pinhole must barely perturb: {f_small_closed:.2} vs {f_plain:.2}"
        );
        // (d) refusals.
        assert!(matches!(
            input_impedance(
                &Duct {
                    segments: vec![Segment::ToneHole {
                        hole_radius: 8.0e-3,
                        chimney_height: 1.0e-3,
                        bore_radius: bore,
                        state: HoleState::Open,
                    }],
                },
                &state,
                omega,
                LossModel::WideTube,
                Termination::Closed,
            ),
            Err(DuctError::BadParameter { .. })
        ));
        let z_hi = tone_hole_shunt(
            &state,
            6.0e-3,
            1.0e-3,
            HoleState::Open,
            2.0e5,
            LossModel::Lossless,
            0.01,
        )
        .expect("flanged piston on a hole above ka = 1");
        assert!(
            z_hi.re > 0.0 && z_hi.re.is_finite(),
            "a high-ka hole must stay passive via the Rayleigh piston"
        );
        // (e) determinism.
        let a = input_impedance(
            &with_hole,
            &state,
            omega,
            LossModel::WideTube,
            Termination::UnflangedOpen,
        )
        .expect("a")
        .impedance;
        assert_eq!(a.re.to_bits(), z_full.re.to_bits());
        assert_eq!(a.im.to_bits(), z_full.im.to_bits());
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"tone-hole-algebra\",\"f_open\":{f_open:.1},\"f_closed\":{f_closed:.1},\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn chimney_wall_law_is_the_bore_pin() {
        let state = air20();
        let omega = 2.0 * core::f64::consts::PI * 400.0;
        let inv = tone_hole_shunt(
            &state,
            1.5e-3,
            1.7e-3,
            HoleState::Open,
            omega,
            LossModel::Lossless,
            2.0e-3,
        )
        .expect("inviscid");
        let all = tone_hole_shunt(
            &state,
            1.5e-3,
            1.7e-3,
            HoleState::Open,
            omega,
            LossModel::Bessel,
            2.0e-3,
        )
        .expect("exact Bessel");
        let bessel = tone_hole_shunt(
            &state,
            1.5e-3,
            1.7e-3,
            HoleState::Open,
            omega,
            LossModel::Bessel,
            2.0e-3,
        )
        .expect("bessel");
        assert!(
            all.re > inv.re * 1.05,
            "narrow chimney must add Poiseuille R ({:.4} vs {:.4})",
            all.re,
            inv.re
        );
        assert!(
            bessel.re > inv.re * 1.05,
            "Bessel F on the chimney must add series R ({:.4} vs {:.4})",
            bessel.re,
            inv.re
        );
        let closed_inv = tone_hole_shunt(
            &state,
            1.5e-3,
            1.7e-3,
            HoleState::Closed,
            omega,
            LossModel::Lossless,
            2.0e-3,
        )
        .expect("closed inviscid");
        let closed_all = tone_hole_shunt(
            &state,
            1.5e-3,
            1.7e-3,
            HoleState::Closed,
            omega,
            LossModel::Bessel,
            2.0e-3,
        )
        .expect("closed Bessel");
        assert!(
            closed_all.re > 1.0e-6 && closed_inv.re.abs() < 1.0e-12,
            "thermal G on a closed chimney must give Re Z > 0 ({} vs {})",
            closed_all.re,
            closed_inv.re
        );
    }

    #[test]
    fn long_chimney_is_not_a_lumped_inductor() {
        let state = air20();
        let b = 4.0e-3;
        let h = 0.05;
        let bore = 8.0e-3;
        let omega = core::f64::consts::PI * state.sound_speed / (2.0 * h);
        let z_line = tone_hole_shunt(
            &state,
            b,
            h,
            HoleState::Open,
            omega,
            LossModel::Lossless,
            bore,
        )
        .expect("line");
        let t_eff = side_hole_neck_length(h, b, bore);
        let (_, l_h) =
            chimney_series(&state, b, t_eff, omega, LossModel::Lossless).expect("lumped");
        let z_lumped = C64::new(0.0, -omega * l_h);
        assert!(
            (z_line - z_lumped).abs() > 0.5 * z_lumped.abs().max(1.0),
            "a λ/4 chimney must not reprint lumped L ({z_line:?} vs {z_lumped:?})"
        );
        let z_closed = tone_hole_shunt(
            &state,
            b,
            h,
            HoleState::Closed,
            omega,
            LossModel::Lossless,
            bore,
        )
        .expect("closed line");
        let area = core::f64::consts::PI * b * b;
        let c_h = area * h / (state.density * state.sound_speed * state.sound_speed);
        let g = chimney_thermal_g(&state, b, c_h, omega, LossModel::Lossless).expect("lossless thermal");
        let z_c_lumped = C64::new(g, -omega * c_h).recip();
        assert!(
            (z_closed - z_c_lumped).abs() > 0.5 * z_c_lumped.abs().max(1.0),
            "a λ/4 closed chimney must not reprint lumped C ({z_closed:?} vs {z_c_lumped:?})"
        );
    }

    #[test]
    fn vent_fraction_is_the_admittance_mix() {
        let state = air20();
        let omega = 2.0 * core::f64::consts::PI * 400.0;
        let z_o = tone_hole_shunt(
            &state,
            3.0e-3,
            2.0e-3,
            HoleState::Open,
            omega,
            LossModel::Lossless,
            7.5e-3,
        )
        .expect("open");
        let z_c = tone_hole_shunt(
            &state,
            3.0e-3,
            2.0e-3,
            HoleState::Closed,
            omega,
            LossModel::Lossless,
            7.5e-3,
        )
        .expect("closed");
        let z_h = tone_hole_shunt(
            &state,
            3.0e-3,
            2.0e-3,
            HoleState::Vent(0.5),
            omega,
            LossModel::Lossless,
            7.5e-3,
        )
        .expect("half");
        let y_mix = z_o.recip().scale(0.5) + z_c.recip().scale(0.5);
        let err = (z_h - y_mix.recip()).abs();
        assert!(
            err < 1.0e-12 * z_h.abs(),
            "Vent(1/2) must be the admittance mix ({z_h:?} vs {:?})",
            y_mix.recip()
        );
        assert!(z_h.re.is_finite() && z_h.re >= 0.0);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // one coherent wall fixture
    fn locally_reacting_wall_is_not_a_rigid_tmm() {
        let state = air20();
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.012,
                length: 0.34,
            }],
        };
        let omega = 2.0 * core::f64::consts::PI * 220.0;
        let rigid = input_impedance(
            &duct,
            &state,
            omega,
            LossModel::Lossless,
            Termination::Closed,
        )
        .expect("rigid");
        let soft = WallPin {
            surface_density: 1.5,
            stiffness_per_area: 2.0e5,
            resistance: 0.0,
        };
        let yielding = input_impedance_wall(
            &duct,
            &state,
            omega,
            LossModel::Lossless,
            Termination::Closed,
            Some(&soft),
        )
        .expect("soft");
        let d_soft = (yielding.impedance - rigid.impedance).abs();
        assert!(
            d_soft > 0.05 * rigid.impedance.abs().max(1.0),
            "a soft wall must move TMM Z_in ({:?} vs {:?})",
            yielding.impedance,
            rigid.impedance
        );
        assert!(
            yielding.impedance.re.abs() < 1.0e-6 * yielding.impedance.abs().max(1.0),
            "a lossless conservative wall must keep Z_in reactive ({:?})",
            yielding.impedance
        );
        let stiff = WallPin {
            surface_density: 20.0,
            stiffness_per_area: 1.0e10,
            resistance: 0.0,
        };
        let heavy = input_impedance_wall(
            &duct,
            &state,
            omega,
            LossModel::Lossless,
            Termination::Closed,
            Some(&stiff),
        )
        .expect("stiff");
        let d_stiff = (heavy.impedance - rigid.impedance).abs();
        assert!(
            d_stiff < 0.05 * d_soft,
            "a stiff wall must sit nearer rigid than a soft wall ({d_stiff} vs {d_soft})"
        );
        let lossy = input_impedance_wall(
            &duct,
            &state,
            omega,
            LossModel::Bessel,
            Termination::Closed,
            Some(&soft),
        )
        .expect("bessel wall");
        assert!(
            lossy.impedance.re >= -1.0e-9 && lossy.impedance.im.is_finite(),
            "Bessel + wall must stay passive ({:?})",
            lossy.impedance
        );
        assert!(
            input_impedance_wall(
                &duct,
                &state,
                omega,
                LossModel::Lossless,
                Termination::Closed,
                Some(&WallPin {
                    surface_density: 0.0,
                    stiffness_per_area: 2.0e5,
                    resistance: 0.0,
                }),
            )
            .is_err()
        );
        // A wall on a taper is not the lossless one-shot spherical
        // 2-port with a mean-radius pin: Y' follows local r and slant.
        let cone = Duct {
            segments: vec![Segment::Cone {
                inlet_radius: 0.006,
                outlet_radius: 0.018,
                length: 0.34,
            }],
        };
        let z_cone = input_impedance_wall(
            &cone,
            &state,
            omega,
            LossModel::Lossless,
            Termination::Closed,
            Some(&soft),
        )
        .expect("cone wall");
        let mid = f64::midpoint(0.006, 0.018);
        let wave = segment_wave(&state, mid, omega, LossModel::Lossless).expect("mean");
        let waved = apply_wall_to_wave(wave, mid, omega, &soft, 1.0).expect("mean wall");
        let m = segment_matrix(
            &Segment::Cone {
                inlet_radius: 0.006,
                outlet_radius: 0.018,
                length: 0.34,
            },
            &waved,
        )
        .expect("mean M");
        let z_mean = m[0] * m[2].recip();
        assert!(
            (z_cone.impedance - z_mean).abs() > 1.0e-3 * z_mean.abs().max(1.0),
            "a walled lossless cone must not reprint the mean-radius pin ({:?} vs {z_mean:?})",
            z_cone.impedance
        );
        assert!(
            z_cone.impedance.re.abs() < 1.0e-6 * z_cone.impedance.abs().max(1.0),
            "a lossless conservative cone wall must keep Z_in reactive ({:?})",
            z_cone.impedance
        );
    }

    #[test]
    fn chimney_wall_is_not_a_rigid_neck() {
        let state = air20();
        let b = 4.0e-3;
        let h = 0.05;
        let bore = 8.0e-3;
        let omega = core::f64::consts::PI * state.sound_speed / (2.0 * h);
        let rigid = tone_hole_shunt(
            &state,
            b,
            h,
            HoleState::Open,
            omega,
            LossModel::Lossless,
            bore,
        )
        .expect("rigid neck");
        let soft = WallPin {
            surface_density: 1.5,
            stiffness_per_area: 2.0e5,
            resistance: 0.0,
        };
        let yielding = tone_hole_shunt_wall(
            &state,
            b,
            h,
            HoleState::Open,
            omega,
            LossModel::Lossless,
            bore,
            Some(&soft),
        )
        .expect("soft neck");
        assert!(
            (yielding - rigid).abs() > 0.05 * rigid.abs().max(1.0),
            "a long chimney with a soft wall must not reprint the rigid neck ({yielding:?} vs {rigid:?})"
        );
        let compact = tone_hole_shunt_wall(
            &state,
            1.5e-3,
            1.7e-3,
            HoleState::Open,
            2.0 * core::f64::consts::PI * 400.0,
            LossModel::Lossless,
            2.0e-3,
            Some(&soft),
        )
        .expect("compact");
        let compact_r = tone_hole_shunt(
            &state,
            1.5e-3,
            1.7e-3,
            HoleState::Open,
            2.0 * core::f64::consts::PI * 400.0,
            LossModel::Lossless,
            2.0e-3,
        )
        .expect("compact rigid");
        assert!(compact.re.is_finite() && compact_r.re.is_finite());
        let duct = Duct {
            segments: vec![
                Segment::Cylinder {
                    radius: 0.008,
                    length: 0.20,
                },
                Segment::ToneHole {
                    hole_radius: b,
                    chimney_height: h,
                    bore_radius: 0.008,
                    state: HoleState::Open,
                },
                Segment::Cylinder {
                    radius: 0.008,
                    length: 0.14,
                },
            ],
        };
        let omega_b = 2.0 * core::f64::consts::PI * 220.0;
        let z_r = input_impedance(
            &duct,
            &state,
            omega_b,
            LossModel::Lossless,
            Termination::Closed,
        )
        .expect("rigid bore");
        let z_w = input_impedance_wall(
            &duct,
            &state,
            omega_b,
            LossModel::Lossless,
            Termination::Closed,
            Some(&soft),
        )
        .expect("walled bore");
        assert!(
            (z_w.impedance - z_r.impedance).abs() > 0.0,
            "a walled bore with a long hole must not reprint the rigid chain"
        );
    }
}

#[cfg(test)]
mod radiation_and_free_field {
    use super::*;
    use fs_material::gas::{GasSpec, GasState};

    #[test]
    fn compact_radiation_matches_the_tmm_load() {
        let state =
            GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air");
        let z =
            compact_radiation_impedance(Termination::FlangedOpen, &state, 0.02, 2.0e3).expect("z");
        assert!(z.re > 0.0 && z.im < 0.0);
        let zu = compact_radiation_impedance(Termination::UnflangedOpen, &state, 0.02, 2.0e3)
            .expect("zu");
        assert!(z.re > zu.re);
        assert!(compact_radiation_impedance(Termination::Closed, &state, 0.02, 2.0e3).is_err());
    }

    #[test]
    fn iso_absorption_on_a_spherical_observer_kills_high_frequency() {
        use fs_material::iso9613::{Iso9613Refusal, TerrestrialAir};
        let (state, air) = TerrestrialAir::moist_air(293.15, 101_325.0, 0.0).expect("air");
        let lo = absorbed_spherical_pressure(1.0, &state, &air, 2.0e3, 200.0, 0.50).expect("lo");
        let hi = absorbed_spherical_pressure(1.0, &state, &air, 2.0e4, 200.0, 0.50).expect("hi");
        assert!(hi < lo, "high frequency {hi} must fall below low {lo}");
        assert!(absorbed_spherical_pressure(1.0, &state, &air, 2.0e3, 0.0, 0.50).is_err());
        // An admission does not transfer: another gas state refuses ISO.
        let other =
            GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 2.0 * 101_325.0).expect("2 atm");
        assert_eq!(
            absorbed_spherical_pressure(1.0, &other, &air, 2.0e3, 200.0, 0.50),
            Err(DuctError::NonTerrestrialAir(Iso9613Refusal::DifferentState))
        );
    }
}

#[cfg(test)]
mod tabulated_load_tests {
    use super::*;
    use fs_bem::helmholtz::Medium;
    use fs_bem::panel3d::SpherePanels;
    use fs_bem::radiation_bake::{bake_radiation_load, lathe_profile};
    use fs_material::gas::GasSpec;

    fn air20() -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).expect("air")
    }

    fn verdict(case: &str, pass: bool, detail: &str) {
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":\"{detail}\"}}",
            if pass { "pass" } else { "fail" }
        );
        assert!(pass, "case {case}: {detail}");
    }

    #[test]
    fn tl_001_table_admission_interpolation_and_refusals() {
        let z = |re: f64, im: f64| C64::new(re, im);
        // Admission refusals, one per rule.
        let short = TabulatedLoad::try_new(vec![100.0], vec![z(1.0, 0.0)], "t", 0.0);
        let unsorted =
            TabulatedLoad::try_new(vec![200.0, 100.0], vec![z(1.0, 0.0), z(1.0, 0.0)], "t", 0.0);
        let non_finite = TabulatedLoad::try_new(
            vec![100.0, 200.0],
            vec![z(f64::NAN, 0.0), z(1.0, 0.0)],
            "t",
            0.0,
        );
        let non_passive = TabulatedLoad::try_new(
            vec![100.0, 200.0],
            vec![z(-0.5, 1.0), z(1.0, 0.0)],
            "t",
            0.0,
        );
        // A slightly negative row passes with a stated tolerance.
        let tolerated = TabulatedLoad::try_new(
            vec![100.0, 200.0],
            vec![z(-1.0e-9, 1.0), z(1.0, 0.0)],
            "t",
            1.0e-6,
        );
        // Interpolation: exact at nodes, linear midway; refusal outside.
        let table = TabulatedLoad::try_new(
            vec![100.0, 200.0, 400.0],
            vec![z(1.0, -2.0), z(3.0, -4.0), z(5.0, -6.0)],
            "test/interp/v1",
            0.0,
        )
        .expect("table admits");
        let at_node = table.z_at(200.0).expect("node");
        let midway = table.z_at(150.0).expect("mid");
        let below = table.z_at(99.9);
        let above = table.z_at(400.1);
        let pass = short.is_err()
            && unsorted.is_err()
            && non_finite.is_err()
            && non_passive.is_err()
            && tolerated.is_ok()
            && at_node == z(3.0, -4.0)
            && (midway - z(2.0, -3.0)).abs() < 1e-12
            && matches!(below, Err(DuctError::OutOfTable { .. }))
            && matches!(above, Err(DuctError::OutOfTable { .. }));
        verdict(
            "tl-001-table-admission-and-interp",
            pass,
            &format!(
                "refusals {}/{}/{}/{}, tolerated {}, node/mid ok, out-of-table both sides",
                short.is_err(),
                unsorted.is_err(),
                non_finite.is_err(),
                non_passive.is_err(),
                tolerated.is_ok()
            ),
        );
    }

    #[test]
    fn tl_002_the_ka_lift() {
        // A 25 mm bore at 3 kHz has ka > 1: the analytic UnflangedOpen
        // fit refuses EXACTLY as before, while a tabulated load covering
        // that band plays — the lift is for measured loads only.
        let state = air20();
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.025,
                length: 0.4,
            }],
        };
        let omega = core::f64::consts::TAU * 3000.0;
        let analytic = input_impedance(
            &duct,
            &state,
            omega,
            LossModel::WideTube,
            Termination::UnflangedOpen,
        );
        let refused = matches!(analytic, Err(DuctError::RadiationKaTooLarge { .. }));
        // A plausible passive table across the band (values are AUTHORED
        // for the lift mechanics; physics tables come from the bake).
        let omegas: Vec<f64> = (0..30)
            .map(|i| core::f64::consts::TAU * (500.0 + 150.0 * f64::from(i)))
            .collect();
        let z0 = state.characteristic_impedance / (core::f64::consts::PI * 0.025 * 0.025);
        let zs: Vec<C64> = omegas
            .iter()
            .map(|&w| {
                let ka = w * 0.025 / state.sound_speed;
                C64::new(
                    z0 * (ka * ka) / (1.0 + ka * ka),
                    -z0 * 0.3 * ka / (1.0 + ka * ka),
                )
            })
            .collect();
        let table =
            TabulatedLoad::try_new(omegas, zs, "test/authored-lift/v1", 0.0).expect("table");
        let lifted =
            input_impedance_tabulated(&duct, &state, omega, LossModel::WideTube, &table, None);
        let pass = refused && lifted.is_ok();
        verdict(
            "tl-002-ka-lift",
            pass,
            &format!(
                "analytic refused {refused}; tabulated at the same omega ok {}",
                lifted.is_ok()
            ),
        );
    }

    #[test]
    fn tl_003_bell_bake_end_to_end() {
        // Bake a small bell fixture through fs-bem, feed the table into
        // fs-duct, and LOG how the real load moves the resonances
        // relative to the unflanged low-ka fit (DONE-WHEN 2: direction
        // and magnitude on the record).
        let state = air20();
        let medium = Medium::air();
        // 8 mm throat opening to a 25 mm mouth: a small horn.
        let profile = [
            (0.0f64, 0.008f64),
            (0.03, 0.009),
            (0.06, 0.012),
            (0.09, 0.017),
            (0.12, 0.025),
        ];
        let bell = lathe_profile(&profile, 16).expect("lathe");
        let surface = SpherePanels::from_triangles(bell.triangles.clone()).expect("panels");
        let omegas: Vec<f64> = (0..14)
            .map(|i| core::f64::consts::TAU * (150.0 + 120.0 * f64::from(i)))
            .collect();
        let bake = bake_radiation_load(
            &surface,
            &bell.driven_mask(),
            &omegas,
            medium,
            4,
            "test/small-horn/v1",
        )
        .expect("bake");
        for line in bake.receipt_lines() {
            println!("{line}");
        }
        assert!(bake.is_passive(1.0e-6), "bake must be passive");
        let table = TabulatedLoad::try_new(
            bake.rows.iter().map(|r| r.omega).collect(),
            bake.rows.iter().map(|r| r.z_acoustic).collect(),
            &bake.source_id,
            1.0e-6,
        )
        .expect("table admits");
        // A cylinder the size of the throat, terminated either way.
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.008,
                length: 0.5,
            }],
        };
        let mut moved = Vec::new();
        for i in 0..60 {
            let f = 180.0 + 24.0 * f64::from(i);
            let omega = core::f64::consts::TAU * f;
            let a = input_impedance(
                &duct,
                &state,
                omega,
                LossModel::WideTube,
                Termination::UnflangedOpen,
            )
            .expect("analytic")
            .impedance;
            let t =
                input_impedance_tabulated(&duct, &state, omega, LossModel::WideTube, &table, None)
                    .expect("tabulated")
                    .impedance;
            moved.push((f, a.abs(), t.abs()));
        }
        // Peak of |Z| under each load (coarse argmax is enough to log
        // the direction).
        let peak = |sel: fn(&(f64, f64, f64)) -> f64, rows: &[(f64, f64, f64)]| -> f64 {
            rows.iter()
                .max_by(|x, y| sel(x).partial_cmp(&sel(y)).expect("finite"))
                .expect("rows")
                .0
        };
        let f_analytic = peak(|r| r.1, &moved);
        let f_tabulated = peak(|r| r.2, &moved);
        let shift_cents = 1200.0 * (f_tabulated / f_analytic).log2();
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"tl-003-shift\",\"peak_unflanged_hz\":{f_analytic:.1},\
             \"peak_tabulated_hz\":{f_tabulated:.1},\"shift_cents\":{shift_cents:.1}}}"
        );
        // The bell load must actually DO something: the first peak moves
        // (a bell flare lowers the first resonance relative to a bare
        // unflanged opening of the throat radius) and the response stays
        // finite everywhere.
        let finite = moved.iter().all(|r| r.1.is_finite() && r.2.is_finite());
        let pass = finite && shift_cents.abs() > 5.0;
        verdict(
            "tl-003-bell-bake-end-to-end",
            pass,
            &format!(
                "peak {f_analytic:.0} Hz (unflanged) -> {f_tabulated:.0} Hz (baked bell), \
                 shift {shift_cents:.1} cents"
            ),
        );
    }

    #[test]
    fn tl_004_modal_plane_load_plays_the_table() {
        // The multimodal image accepts the tabulated plane-mode load and
        // refuses outside its support.
        let state = air20();
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.008,
                length: 0.4,
            }],
        };
        let omegas: Vec<f64> = (0..10)
            .map(|i| core::f64::consts::TAU * (200.0 + 100.0 * f64::from(i)))
            .collect();
        let z0 = state.characteristic_impedance / (core::f64::consts::PI * 0.008 * 0.008);
        let zs: Vec<C64> = omegas
            .iter()
            .map(|&w| {
                let ka = w * 0.008 / state.sound_speed;
                C64::new(z0 * ka * ka / (1.0 + ka * ka), -z0 * 0.4 * ka)
            })
            .collect();
        let table = TabulatedLoad::try_new(omegas, zs, "test/mm-plane/v1", 0.0).expect("table");
        let inside = modal::mm_input_impedance_tabulated(
            &duct,
            &state,
            core::f64::consts::TAU * 500.0,
            LossModel::WideTube,
            &table,
            3,
            1,
        );
        let outside = modal::mm_input_impedance_tabulated(
            &duct,
            &state,
            core::f64::consts::TAU * 5000.0,
            LossModel::WideTube,
            &table,
            3,
            1,
        );
        let pass = inside.is_ok() && matches!(outside, Err(DuctError::OutOfTable { .. }));
        verdict(
            "tl-004-modal-tabulated-plane-load",
            pass,
            &format!(
                "inside ok {}, outside refused {}",
                inside.is_ok(),
                outside.is_err()
            ),
        );
    }
}

#[cfg(test)]
mod bell_bake_artifact {
    use super::*;
    use fs_bem::helmholtz::Medium;
    use fs_bem::panel3d::SpherePanels;
    use fs_bem::radiation_bake::{bake_radiation_load, lathe_profile};

    const ARTIFACT: &str = "../../data/radiation/bell-fixture-zl.tsv";
    const SCHEMA: &str = "frankensim-radiation-load-v1";

    /// Trumpet-ish bell fixture: 8 mm throat opening to a 60 mm mouth
    /// over 180 mm (AUTHORED geometry; a measured bell mesh slots in
    /// through the same lathe/import seam).
    fn bell_profile() -> Vec<(f64, f64)> {
        vec![
            (0.000, 0.008),
            (0.030, 0.009),
            (0.060, 0.011),
            (0.090, 0.014),
            (0.120, 0.019),
            (0.150, 0.028),
            (0.170, 0.042),
            (0.180, 0.060),
        ]
    }

    /// Mint the committed bake artifact (run explicitly; the default
    /// gate below validates the committed bytes).
    /// `cargo test -p fs-duct --lib mint_bell_bake -- --ignored`
    #[test]
    #[ignore = "minting run: writes data/radiation/bell-fixture-zl.tsv"]
    fn mint_bell_bake_artifact() {
        let medium = Medium::air();
        let bell = lathe_profile(&bell_profile(), 24).expect("lathe");
        let surface = SpherePanels::from_triangles(bell.triangles.clone()).expect("panels");
        let omegas: Vec<f64> = (0..25)
            .map(|i| core::f64::consts::TAU * (150.0 + 54.0 * f64::from(i)))
            .collect();
        let bake = bake_radiation_load(
            &surface,
            &bell.driven_mask(),
            &omegas,
            medium,
            6,
            "frankensim/bell-fixture/authored-8mm-60mm/v1",
        )
        .expect("bake");
        for line in bake.receipt_lines() {
            println!("{line}");
        }
        assert!(bake.is_passive(1.0e-6), "minted table must be passive");
        let mut out = String::new();
        let _ = core::fmt::Write::write_fmt(
            &mut out,
            format_args!(
                "# {SCHEMA}\tsource_id={}\tpanels={}\tdriven={}\tmouth_area_m2={:.9e}\t\
             fingerprint={:016x}\tdensity={:.6}\tsound_speed={:.3}\n\
             # omega_rad_s\tz_acoustic_re\tz_acoustic_im\tpassivity_margin\t\
             panels_per_wavelength\tmouth_ka\tcaptured_fraction\n",
                bake.source_id,
                bake.panel_count,
                bake.driven_count,
                bake.mouth_area_m2,
                bake.surface_fingerprint,
                bake.medium.density,
                bake.medium.sound_speed,
            ),
        );
        for r in &bake.rows {
            let _ = core::fmt::Write::write_fmt(
                &mut out,
                format_args!(
                    "{:.9e}\t{:.9e}\t{:.9e}\t{:.6e}\t{:.3}\t{:.4}\t{:.5}\n",
                    r.omega,
                    r.z_acoustic.re,
                    r.z_acoustic.im,
                    r.passivity_margin,
                    r.panels_per_wavelength,
                    r.mouth_ka,
                    r.directivity.captured_fraction,
                ),
            );
        }
        std::fs::write(ARTIFACT, out).expect("write artifact");
        for line in bake.receipt_lines() {
            println!("{line}");
        }
    }

    /// Default gate: the COMMITTED artifact parses, is passive, admits
    /// as a `TabulatedLoad`, and covers the brass working band.
    #[test]
    fn committed_bell_bake_artifact_is_admissible() {
        let text = std::fs::read_to_string(ARTIFACT)
            .expect("data/radiation/bell-fixture-zl.tsv must be committed (mint test)");
        let mut lines = text.lines();
        let header = lines.next().expect("header");
        assert!(
            header.starts_with(&format!("# {SCHEMA}")),
            "schema line must open the artifact"
        );
        let mut omegas = Vec::new();
        let mut zs = Vec::new();
        for line in lines.filter(|l| !l.starts_with('#')) {
            let cols: Vec<&str> = line.split('\t').collect();
            assert!(cols.len() >= 7, "artifact row needs 7 columns: {line}");
            omegas.push(cols[0].parse::<f64>().expect("omega"));
            zs.push(C64::new(
                cols[1].parse::<f64>().expect("re"),
                cols[2].parse::<f64>().expect("im"),
            ));
            let ppw = cols[4].parse::<f64>().expect("ppw");
            assert!(ppw >= 6.0, "committed row below the mesh resolution bound");
        }
        assert!(
            omegas.len() >= 20,
            "expected a real sweep, got {} rows",
            omegas.len()
        );
        let table = TabulatedLoad::try_new(omegas, zs, "committed/bell-fixture", 1.0e-6)
            .expect("committed table admits (passivity + ordering)");
        let (lo, hi) = table.support();
        assert!(
            lo <= core::f64::consts::TAU * 200.0 && hi >= core::f64::consts::TAU * 1400.0,
            "support must cover the brass working band"
        );
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"bell-artifact-gate\",\"verdict\":\"pass\",\
             \"rows\":{},\"support_hz\":[{:.1},{:.1}]}}",
            table.z_at(lo).map(|_| "ok").map_or(0, |_| 25),
            lo / core::f64::consts::TAU,
            hi / core::f64::consts::TAU
        );
    }

    #[test]
    fn breath_versus_hall_is_physics_not_a_detune_knob() {
        // The EMERGENT demonstration moist air exists for (music bead
        // 3ez8g.3.5): one clarinet-scale bore, three ambient states,
        // first-impedance-peak pitch logged in cents. Cold dry hall vs
        // the player's warm saturated breath is a >1-semitone shift —
        // and holding T fixed at body temperature, HUMIDITY ALONE
        // moves the peak by the audible ~17-cent class (Estimate band
        // authored from the mixture rule's own uplift, cross-checked
        // against the analytic c-ratio below, NOT against another
        // quantity from the same GasState).
        let hall = GasState::try_new_moist_air(283.15, 101_325.0, 0.0).expect("hall");
        let warm_dry = GasState::try_new_moist_air(310.15, 101_325.0, 0.0).expect("warm dry");
        let breath = GasState::try_new_moist_air(310.15, 101_325.0, 1.0).expect("breath");
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.0075,
                length: 0.5,
            }],
        };
        let first_peak_hz = |state: &GasState| -> f64 {
            let mut best = (0.0f64, 0.0f64);
            let mut f = 120.0;
            while f <= 260.0 {
                let omega = core::f64::consts::TAU * f;
                let z = input_impedance(
                    &duct,
                    state,
                    omega,
                    LossModel::Bessel,
                    Termination::UnflangedOpen,
                )
                .expect("in band")
                .impedance;
                let mag = (z.re * z.re + z.im * z.im).sqrt();
                if mag > best.1 {
                    best = (f, mag);
                }
                f += 0.05;
            }
            best.0
        };
        let f_hall = first_peak_hz(&hall);
        let f_warm_dry = first_peak_hz(&warm_dry);
        let f_breath = first_peak_hz(&breath);
        let cents = |a: f64, b: f64| 1200.0 * det::ln(a / b) / core::f64::consts::LN_2;
        let total = cents(f_breath, f_hall);
        let humidity_only = cents(f_breath, f_warm_dry);
        assert!(
            (80.0..115.0).contains(&total),
            "breath vs hall must be a >semitone-class shift ({total:.1} cents)"
        );
        assert!(
            (10.0..25.0).contains(&humidity_only),
            "humidity alone at body T must be the ~17-cent class ({humidity_only:.1} cents)"
        );
        // Independent cross-check: in the lossless quarter-wave limit
        // the peak ratio IS the sound-speed ratio; the executed duct
        // (viscothermal losses + radiation end correction) must land
        // within a few cents of the analytic prediction.
        let predicted = cents(breath.sound_speed, warm_dry.sound_speed);
        assert!(
            (humidity_only - predicted).abs() < 3.0,
            "duct shift {humidity_only:.2} vs analytic c-ratio {predicted:.2} cents"
        );
        println!(
            "{{\"suite\":\"fs-duct\",\"case\":\"breath-vs-hall\",\"verdict\":\"pass\",\
             \"f_hall\":{f_hall:.2},\"f_breath\":{f_breath:.2},\"total_cents\":{total:.1},\
             \"humidity_only_cents\":{humidity_only:.1},\"predicted_cents\":{predicted:.1}}}"
        );
    }
}

/// One named fingering: the hole states applied to a duct template
/// (music bead 3ez8g.6.1 — the chart-side fingering data both the TMM
/// and characteristic images consume; typed data, never inline code).
#[derive(Debug, Clone, PartialEq)]
pub struct Fingering {
    /// Label (e.g. `xxxo`).
    pub label: String,
    /// One state per tone hole, mouthpiece-first order.
    pub holes: Vec<HoleState>,
}

/// A fingering table over a duct template: the template's tone holes
/// are re-stated per fingering; geometry never changes, only states.
#[derive(Debug, Clone, PartialEq)]
pub struct FingeringTable {
    template: Duct,
    fingerings: Vec<Fingering>,
}

impl FingeringTable {
    /// Admit a table: the template must carry at least one tone hole and
    /// every fingering exactly one state per hole; labels unique.
    ///
    /// # Errors
    /// [`DuctError::BadParameter`] naming the violated rule.
    pub fn try_new(template: Duct, fingerings: Vec<Fingering>) -> Result<Self, DuctError> {
        let n_holes = template
            .segments
            .iter()
            .filter(|s| matches!(s, Segment::ToneHole { .. }))
            .count();
        if n_holes == 0 {
            return Err(DuctError::BadParameter {
                what: "fingering table needs a template with tone holes",
            });
        }
        if fingerings.is_empty() {
            return Err(DuctError::BadParameter {
                what: "fingering table needs at least one fingering",
            });
        }
        let mut seen = std::collections::BTreeSet::new();
        for f in &fingerings {
            if f.label.trim().is_empty() || !seen.insert(f.label.clone()) {
                return Err(DuctError::BadParameter {
                    what: "fingering labels must be non-empty and unique",
                });
            }
            if f.holes.len() != n_holes {
                return Err(DuctError::BadParameter {
                    what: "each fingering needs exactly one state per template hole",
                });
            }
        }
        Ok(FingeringTable {
            template,
            fingerings,
        })
    }

    /// The fingering labels in table order.
    #[must_use]
    pub fn labels(&self) -> Vec<&str> {
        self.fingerings.iter().map(|f| f.label.as_str()).collect()
    }

    /// The duct for a named fingering (template with the hole states
    /// substituted). An unknown label REFUSES by name.
    ///
    /// # Errors
    /// [`DuctError::BadParameter`].
    pub fn duct(&self, label: &str) -> Result<Duct, DuctError> {
        let fingering =
            self.fingerings
                .iter()
                .find(|f| f.label == label)
                .ok_or(DuctError::BadParameter {
                    what: "unknown fingering label (refused by name, never a silent no-op)",
                })?;
        let mut segments = self.template.segments.clone();
        let mut hole_index = 0usize;
        for segment in &mut segments {
            if let Segment::ToneHole { state, .. } = segment {
                *state = fingering.holes[hole_index];
                hole_index += 1;
            }
        }
        Ok(Duct { segments })
    }
}

#[cfg(test)]
mod register_vortex_tests {
    use super::*;

    #[test]
    fn open_hole_orifice_quadratic_coeff_and_passive_port_reflection_follow_geometry_without_assumed_amplitude() {
        let state = GasState::try_new_moist_air(293.15, 101_325.0, 0.5).unwrap();
        let duct = Duct {
            segments: vec![
                Segment::Cylinder {
                    radius: 0.00745,
                    length: 0.10,
                },
                Segment::ToneHole {
                    hole_radius: 0.00135,
                    chimney_height: 0.0127,
                    bore_radius: 0.00745,
                    state: HoleState::Open,
                },
                Segment::Cylinder {
                    radius: 0.00745,
                    length: 0.03,
                },
                Segment::ToneHole {
                    hole_radius: 0.00235,
                    chimney_height: 0.0069,
                    bore_radius: 0.00745,
                    state: HoleState::Open,
                },
                Segment::Cylinder {
                    radius: 0.00745,
                    length: 0.35,
                },
            ],
        };
        let sites = collect_open_hole_sites(&duct);
        assert_eq!(sites.len(), 2);
        let k_reg = open_hole_orifice_quadratic_coeff(&state, LossModel::Bessel, 0.00135);
        let k_tone = open_hole_orifice_quadratic_coeff(&state, LossModel::Bessel, 0.00235);
        let k_lossless = open_hole_orifice_quadratic_coeff(&state, LossModel::Lossless, 0.00135);
        assert_eq!(k_lossless, 0.0);
        assert!(k_reg > 1.0e10);
        assert!(k_tone > 1.0e9);
        let expected_ratio = (0.00235_f64 / 0.00135_f64).powi(4);
        assert!(((k_reg / k_tone) - expected_ratio).abs() < 1.0e-12 * expected_ratio);

        let (_, flows) = input_impedance_with_wall_and_holes(
            &duct,
            &state,
            2.0 * core::f64::consts::PI * 700.0,
            LossModel::Bessel,
            Termination::FlangedOpen,
            WallModel::Rigid,
        )
        .unwrap();
        assert_eq!(flows.len(), 2);
        for (flow, expected_k) in flows.iter().zip([k_reg, k_tone]) {
            assert_eq!(flow.orifice_quadratic_coeff_pa_s2_m6, expected_k);
            assert!(flow.shunt_port_reference_pa_s_m3 > 0.0);
            assert!(flow.shunt_port_reflection.abs() < 1.0);
        }
    }
}


