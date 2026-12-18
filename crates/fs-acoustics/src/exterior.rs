//! Level 4 of the acoustics formulation ladder: exterior Helmholtz radiation
//! BEM lane (wrapping `fs-bem::helmholtz` Burton–Miller combined-field solver,
//! strictly separated from Laplace screening) plus exact pulsating-sphere and
//! baffled-piston analytical impedance oracles.

use core::f64::consts::PI;

use fs_bem::helmholtz::{
    Formulation, RadiationSolution, baffled_piston_face_impedance, solve_radiation,
};
use fs_bem::panel3d::SpherePanels;
use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_math::c64::C64;

use crate::qoi::{
    AcousticReference, FrequencyWeighting, PhasorConvention, SoundPowerLevel,
};
use crate::{ACOUSTICS_RECEIPT_DOMAIN, AcousticError, AcousticMedium};

/// Exact analytical surface radiation impedance and radiated power of a uniform
/// pulsating sphere (monopole) of radius `a` and normal velocity phasor `v_n`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalyticRadiatorReport {
    /// Dimensionless Helmholtz number `k * a`.
    pub ka: f64,
    /// Specific radiation impedance `Z_rad = p_a / v_n` [Pa·s/m].
    pub specific_impedance: C64,
    /// Radiation efficiency `sigma = Re(Z_rad) / (rho * c)`.
    pub radiation_efficiency: f64,
    /// Time-averaged radiated acoustic power `W` [W].
    pub radiated_power_w: f64,
    /// Typed Sound Power Level (SWL) [dB re 1 pW].
    pub swl: SoundPowerLevel,
}

/// Exact analytical pulsating sphere (monopole):
/// in `e^{-i omega t}`: `Z_rad = rho c * ((ka)^2 - i ka) / (1 + (ka)^2)`.
/// in `e^{+i omega t}`: `Z_rad = rho c * ((ka)^2 + i ka) / (1 + (ka)^2)`.
pub fn pulsating_sphere_analytic(
    radius_m: f64,
    freq_hz: f64,
    v_n: C64,
    medium: AcousticMedium,
    convention: PhasorConvention,
) -> Result<AnalyticRadiatorReport, AcousticError> {
    if !radius_m.is_finite() || radius_m <= 0.0 || !v_n.re.is_finite() || !v_n.im.is_finite() {
        return Err(AcousticError::InvalidInput(
            "pulsating sphere requires positive radius and finite velocity",
        ));
    }
    let (_omega, k) = medium.omega_and_k(freq_hz)?;
    let ka = k * radius_m;
    let z0 = medium.specific_impedance();
    let denom = 1.0 + ka * ka;
    let im_sign = if convention.is_exp_minus_iwt() {
        -1.0
    } else {
        1.0
    };
    let z_rad = C64::new(z0 * ka * ka / denom, im_sign * z0 * ka / denom);
    let area = 4.0 * PI * radius_m * radius_m;
    let radiated_power_w = convention.power_factor() * area * z_rad.re * v_n.norm_sq();
    let swl = SoundPowerLevel::from_power_w(
        radiated_power_w,
        freq_hz,
        AcousticReference::SoundPower,
        FrequencyWeighting::Z,
        convention,
    )?;
    Ok(AnalyticRadiatorReport {
        ka,
        specific_impedance: z_rad,
        radiation_efficiency: z_rad.re / z0,
        radiated_power_w,
        swl,
    })
}

/// Exact analytical baffled circular piston radiation impedance (Rayleigh
/// integral / Bessel–Struve formula delegated to `fs-bem::helmholtz`).
pub fn baffled_piston_analytic(
    radius_m: f64,
    freq_hz: f64,
    v_n: C64,
    medium: AcousticMedium,
    convention: PhasorConvention,
) -> Result<AnalyticRadiatorReport, AcousticError> {
    if !radius_m.is_finite() || radius_m <= 0.0 || !v_n.re.is_finite() || !v_n.im.is_finite() {
        return Err(AcousticError::InvalidInput(
            "baffled piston requires positive radius and finite velocity",
        ));
    }
    let (_omega, k) = medium.omega_and_k(freq_hz)?;
    let ka = k * radius_m;
    let z_face = baffled_piston_face_impedance(radius_m, k, medium.to_bem_medium())?;
    let area = PI * radius_m * radius_m;
    // Convert face impedance `p_avg / v_n` from `fs-bem`'s `e^{-i omega t}` convention if needed.
    let z_spec = if convention.is_exp_minus_iwt() {
        C64::new(z_face.re, -z_face.im.abs())
    } else {
        C64::new(z_face.re, z_face.im.abs())
    };
    let z0 = medium.specific_impedance();
    let radiated_power_w = convention.power_factor() * area * z_spec.re * v_n.norm_sq();
    let swl = SoundPowerLevel::from_power_w(
        radiated_power_w,
        freq_hz,
        AcousticReference::SoundPower,
        FrequencyWeighting::Z,
        convention,
    )?;
    Ok(AnalyticRadiatorReport {
        ka,
        specific_impedance: z_spec,
        radiation_efficiency: z_spec.re / z0,
        radiated_power_w,
        swl,
    })
}

/// Exterior Helmholtz BEM solution wrapped with acoustic QoIs, conditioning
/// diagnostics, and BLAKE3 provenance (strictly separated from Laplace screening).
#[derive(Debug, Clone)]
pub struct ExteriorBemReport {
    /// Underlying `fs-bem::helmholtz` radiation solution (`e^{-i omega t}`, Peak phasor).
    pub solution: RadiationSolution,
    /// Formulation used (`BurtonMiller` for production; `PlainCbie` for resonance contrast).
    pub formulation: Formulation,
    /// Analysis frequency [Hz].
    pub freq_hz: f64,
    /// Typed Sound Power Level [dB re 1 pW] (or `None` if radiated power `<= 0`).
    pub swl: Option<SoundPowerLevel>,
    /// Mean surface-averaged specific radiation impedance `Z_mean = mean(p / v_n)` for uniform `v_n`.
    pub mean_specific_impedance: C64,
    /// Honest authority color (`Color::Estimated`).
    pub color: Color,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Run the exterior Helmholtz BEM lane on a closed panelized surface.
///
/// Uses `fs-bem::helmholtz`'s pinned `PeakExpMinusIwt` (`e^{-i omega t}`) convention.
/// Production calls should select [`Formulation::BurtonMiller`] so interior
/// fictitious resonances (`ka = pi, 2*pi, ...`) never corrupt exterior radiation.
pub fn solve_exterior_bem(
    surface: &SpherePanels,
    freq_hz: f64,
    medium: AcousticMedium,
    normal_velocity: &[C64],
    formulation: Formulation,
    gate: &CancelGate,
) -> Result<ExteriorBemReport, AcousticError> {
    if gate.is_requested() {
        return Err(AcousticError::Cancelled);
    }
    let (_omega, k) = medium.omega_and_k(freq_hz)?;
    let sol = solve_radiation(
        surface,
        k,
        medium.to_bem_medium(),
        normal_velocity,
        formulation,
    )?;
    if gate.is_requested() {
        return Err(AcousticError::Cancelled);
    }

    let areas = surface.areas();
    let mut total_area = 0.0_f64;
    let mut z_weighted = C64::ZERO;
    for ((&p, &v), &a) in sol.pressure.iter().zip(normal_velocity).zip(areas) {
        if v.norm_sq() > 1.0e-30 {
            z_weighted = z_weighted + (p * v.recip()).scale(a);
            total_area += a;
        }
    }
    let mean_specific_impedance = if total_area > 0.0 {
        z_weighted.scale(1.0 / total_area)
    } else {
        C64::ZERO
    };

    let swl = if sol.radiated_power > 0.0 {
        Some(SoundPowerLevel::from_power_w(
            sol.radiated_power,
            freq_hz,
            AcousticReference::SoundPower,
            FrequencyWeighting::Z,
            PhasorConvention::PeakExpMinusIwt,
        )?)
    } else {
        None
    };

    let mut payload = Vec::with_capacity(64 + sol.pressure.len() * 16);
    payload.extend_from_slice(b"EXT_BEM");
    payload.extend_from_slice(&freq_hz.to_bits().to_le_bytes());
    payload.extend_from_slice(&sol.radiated_power.to_bits().to_le_bytes());
    payload.extend_from_slice(&sol.condition_lower_bound.to_bits().to_le_bytes());
    for &p in &sol.pressure {
        payload.extend_from_slice(&p.re.to_bits().to_le_bytes());
        payload.extend_from_slice(&p.im.to_bits().to_le_bytes());
    }
    let receipt_digest = hash_domain(ACOUSTICS_RECEIPT_DOMAIN, &payload);

    Ok(ExteriorBemReport {
        solution: sol,
        formulation,
        freq_hz,
        swl,
        mean_specific_impedance,
        color: Color::Estimated {
            estimator: "fs-acoustics:exterior-helmholtz-bem:v1".into(),
            dispersion: 0.0,
        },
        receipt_digest,
    })
}

/// Build an exterior icosphere surface (`radius_m`, `subdivisions`) for BEM validation.
pub fn icosphere_surface(radius_m: f64, subdivisions: u32) -> Result<SpherePanels, AcousticError> {
    SpherePanels::icosphere(radius_m, subdivisions)
        .map_err(|e| AcousticError::Bem(format!("{e:?}")))
}
