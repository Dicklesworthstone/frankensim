//! `fs-acoustics` — commercial NVH and acoustic simulation formulation ladder
//! (bead `frankensim-ext-acoustics-core-0ja4`, Layer L3).
//!
//! # Formulation Ladder
//! 1. [`qoi`]: semantic logarithmic QoI types (`SPL`, `SWL`, IEC 61672 `A`/`C`/`Z`
//!    weighting, declared `PhasorConvention`, sesquilinear Hermitian power vs
//!    transpose reciprocity).
//! 2. [`duct`]: lumped impedances and 1-D characteristic duct networks
//!    (straight ducts, expansion-chamber mufflers, side-branch Helmholtz
//!    resonators, orifices, branched nodal-admittance networks).
//! 3. [`interior`]: interior frequency-domain Helmholtz FEM with complex
//!    impedance boundaries and time-domain staggered first-order symplectic
//!    pressure–velocity acoustics.
//! 4. [`coupling`]: power-reciprocal structural–acoustic coupling closing
//!    discrete interface power in both frequency and time domains.
//! 5. [`exterior`]: exterior Helmholtz BEM lane wrapping `fs-bem::helmholtz`
//!    (Burton–Miller combined-field resonance robustness) plus pulsating-sphere
//!    and baffled-piston analytical impedance oracles.
//! 6. [`sources`]: uniform subsonic convected Helmholtz propagation and
//!    identity-preserving NVH source ladder (EM orders, gear mesh, imbalance,
//!    combustion, valve/flow, Lighthill/FW-H hybrid metadata).

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::TAU;
use core::fmt;

use fs_bem::helmholtz::HelmholtzError;
use fs_math::c64::C64;
use fs_math::det;

pub mod coupling;
pub mod duct;
pub mod exterior;
pub mod interior;
pub mod qoi;
pub mod sources;

/// Domain separator for BLAKE3 acoustic receipts.
pub const ACOUSTICS_RECEIPT_DOMAIN: &str = "frankensim.fs_acoustics.v1";

/// Hard upper bound on 1-D duct network nodes.
pub const MAX_DUCT_NODES: usize = 512;

/// Hard upper bound on interior 1-D Helmholtz / FDTD cells.
pub const MAX_INTERIOR_CELLS: usize = 16_384;

/// Hard upper bound on time-domain steps per single call.
pub const MAX_TIME_STEPS: usize = 200_000;

/// Hard upper bound on coupled structural modes.
pub const MAX_STRUCTURAL_MODES: usize = 256;

/// Structured refusal surface for `fs-acoustics`.
#[derive(Debug, Clone, PartialEq)]
pub enum AcousticError {
    /// Invalid physical parameter, dimension, frequency, or topology.
    InvalidInput(&'static str),
    /// Non-finite scalar or complex state encountered.
    NonFinite(&'static str),
    /// Requested problem exceeds a declared node, cell, mode, or step budget.
    BudgetExceeded(&'static str),
    /// Linear or BEM system matrix is singular or ill-conditioned.
    SingularSystem(&'static str),
    /// Cooperative cancellation triggered via [`fs_exec::CancelGate`].
    Cancelled,
    /// Regime falls outside this formulation rung and requires explicit escalation
    /// (e.g. nonuniform vortical flow → LEE/APE/CAA, narrow-gap thermoviscous,
    /// or thermoacoustic instability).
    EscalationRequired(&'static str),
    /// Passive-boundary or stability law violated (e.g. `Re(Z) < 0` or `CFL > 1`).
    StabilityRefusal(&'static str),
    /// Exterior `fs-bem::helmholtz` solver refused.
    Bem(String),
}

impl fmt::Display for AcousticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "acoustics invalid input: {msg}"),
            Self::NonFinite(msg) => write!(f, "acoustics non-finite value: {msg}"),
            Self::BudgetExceeded(msg) => write!(f, "acoustics budget exceeded: {msg}"),
            Self::SingularSystem(msg) => write!(f, "acoustics singular system: {msg}"),
            Self::Cancelled => write!(f, "acoustics computation cancelled"),
            Self::EscalationRequired(msg) => write!(f, "acoustics escalation required: {msg}"),
            Self::StabilityRefusal(msg) => write!(f, "acoustics stability/passivity refusal: {msg}"),
            Self::Bem(msg) => write!(f, "acoustics exterior BEM refusal: {msg}"),
        }
    }
}

impl std::error::Error for AcousticError {}

impl From<HelmholtzError> for AcousticError {
    fn from(value: HelmholtzError) -> Self {
        Self::Bem(format!("{value:?}"))
    }
}

/// Homogeneous isotropic acoustic fluid medium in SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticMedium {
    /// Ambient density `rho_0` [kg/m^3] (`> 0`).
    pub density_kg_m3: f64,
    /// Isentropic speed of sound `c_0` [m/s] (`> 0`).
    pub sound_speed_m_s: f64,
}

impl AcousticMedium {
    /// Construct and validate an acoustic medium in SI units.
    pub fn new(density_kg_m3: f64, sound_speed_m_s: f64) -> Result<Self, AcousticError> {
        if !density_kg_m3.is_finite()
            || density_kg_m3 <= 0.0
            || !sound_speed_m_s.is_finite()
            || sound_speed_m_s <= 0.0
        {
            return Err(AcousticError::InvalidInput(
                "medium density and sound speed must be finite and positive",
            ));
        }
        Ok(Self {
            density_kg_m3,
            sound_speed_m_s,
        })
    }

    /// Standard dry air at 20 °C, 101.325 kPa (`rho = 1.2041 kg/m^3`, `c = 343.21 m/s`).
    #[must_use]
    pub const fn air_20c() -> Self {
        Self {
            density_kg_m3: 1.2041,
            sound_speed_m_s: 343.21,
        }
    }

    /// Fresh water at 20 °C (`rho = 998.2 kg/m^3`, `c = 1482.0 m/s`).
    #[must_use]
    pub const fn water_20c() -> Self {
        Self {
            density_kg_m3: 998.2,
            sound_speed_m_s: 1482.0,
        }
    }

    /// Specific characteristic acoustic impedance `Z_0 = rho_0 * c_0` [Pa·s/m].
    #[must_use]
    pub fn specific_impedance(&self) -> f64 {
        self.density_kg_m3 * self.sound_speed_m_s
    }

    /// Duct characteristic acoustic impedance `Z_duct = rho_0 * c_0 / area` [Pa·s/m^3].
    pub fn duct_impedance(&self, area_m2: f64) -> Result<f64, AcousticError> {
        if !area_m2.is_finite() || area_m2 <= 0.0 {
            return Err(AcousticError::InvalidInput("duct area must be positive"));
        }
        Ok(self.specific_impedance() / area_m2)
    }

    /// Angular frequency `omega = 2 * pi * f` [rad/s] and wavenumber `k = omega / c_0` [1/m].
    pub fn omega_and_k(&self, freq_hz: f64) -> Result<(f64, f64), AcousticError> {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return Err(AcousticError::InvalidInput(
                "frequency must be finite and strictly positive",
            ));
        }
        let omega = TAU * freq_hz;
        let k = omega / self.sound_speed_m_s;
        if !omega.is_finite() || !k.is_finite() {
            return Err(AcousticError::NonFinite("omega or wavenumber"));
        }
        Ok((omega, k))
    }

    /// Convert to `fs_bem::helmholtz::Medium`.
    #[must_use]
    pub const fn to_bem_medium(&self) -> fs_bem::helmholtz::Medium {
        fs_bem::helmholtz::Medium {
            density: self.density_kg_m3,
            sound_speed: self.sound_speed_m_s,
        }
    }
}

/// Deterministic complex exponential `exp(z)` via `fs_math::det`.
#[inline]
pub(crate) fn c_exp(z: C64) -> C64 {
    let r = det::exp(z.re);
    let (s, c) = det::sin_cos(z.im);
    C64::new(r * c, r * s)
}

/// Deterministic complex cosine `cos(z) = (exp(i z) + exp(-i z)) / 2`.
#[inline]
pub(crate) fn c_cos(z: C64) -> C64 {
    let iz = C64::new(-z.im, z.re);
    let neg_iz = C64::new(z.im, -z.re);
    (c_exp(iz) + c_exp(neg_iz)).scale(0.5)
}

/// Deterministic complex sine `sin(z) = (exp(i z) - exp(-i z)) / (2 i)`.
#[inline]
pub(crate) fn c_sin(z: C64) -> C64 {
    let iz = C64::new(-z.im, z.re);
    let neg_iz = C64::new(z.im, -z.re);
    let diff = c_exp(iz) - c_exp(neg_iz);
    // Dividing by `2i` is multiplying by `-0.5 i`: `(a + i b) * (-0.5 i) = 0.5 b - 0.5 i a`.
    C64::new(0.5 * diff.im, -0.5 * diff.re)
}

/// Complex unit imaginary `i = (0, 1)`.
#[inline]
pub(crate) const fn c_i() -> C64 {
    C64::new(0.0, 1.0)
}

/// Deterministic base-10 logarithm `log10(x) = ln(x) / ln(10)` via `fs_math::det`.
#[inline]
pub(crate) fn det_log10(x: f64) -> f64 {
    det::ln(x) / core::f64::consts::LN_10
}

/// Deterministic `10^x = exp(x * ln(10))` via `fs_math::det`.
#[inline]
pub(crate) fn det_pow10(x: f64) -> f64 {
    det::exp(x * core::f64::consts::LN_10)
}
