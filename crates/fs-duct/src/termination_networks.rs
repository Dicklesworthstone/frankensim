//! Physical brass mute geometry builders & moving hand/plunger bell-load
//! interpolator (bead `frankensim-brass-realism-qbn7x.3`).
//!
//! Computes **strictly passive** complex bell-termination impedances
//! `Z_load(ω) = P_bell / U_bell` (`Re(Z_load) >= 0` for all `ω > 0`) under the
//! repository's pinned `e^{-i ω t}` harmonic convention (`fs-duct` / `fs-bem`,
//! so inertance is `Z = R - i ω L` with `Im(Z) < 0` and cavity compliance is
//! `Y = G_th - i ω C` with `Im(Z_C) > 0`) and volume-velocity radiation
//! transmission ratios `H_u(ω) = U_out / U_bell` from explicit SI physical
//! geometry (volumes `[m^3]`, channel areas `[m^2]`, lengths `[m]`,
//! thermoviscous gas state), exporting directly to [`crate::TabulatedLoad`]
//! for coupled bore impedance sweeps and multimodal time-domain loops.
//!
//! # Physics Basis & Provenance
//! Grounded in lumped/distributed acoustic network formulations of Backus
//! (1976, JASA 60:470), Sluchin & Caussé (1991), and Dell et al. (ISMA 2010).
//! Nominal convenience constructors (`trumpet_*`, `horn_hand_in_bell`) are
//! explicitly labelled `authored-estimate` textbook scales — not measured
//! proprietary mute scans. Zero phenomenological Gaussian bumps are used.

#![allow(missing_docs)]

use core::f64::consts::{PI, TAU};
use crate::{DuctError, TabulatedLoad, Termination, compact_radiation_impedance};
use fs_material::gas::GasState;
use fs_math::c64::C64;
use fs_math::det;

/// Fail-closed validation error for physical brass mute models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuteError {
    pub detail: String,
}

impl MuteError {
    fn new(detail: impl Into<String>) -> Self {
        Self { detail: detail.into() }
    }
}

impl core::fmt::Display for MuteError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for MuteError {}

impl From<DuctError> for MuteError {
    fn from(e: DuctError) -> Self {
        Self::new(format!("fs-duct error: {e:?}"))
    }
}

/// Complex termination impedance and volume-velocity transmission at one `ω`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuteEval {
    /// Acoustic load impedance seen looking out of the bell [Pa s / m^3] (`Re >= 0`).
    pub z_load: C64,
    /// Dimensionless volume-velocity transmission ratio `U_radiated / U_bell`.
    pub h_velocity: C64,
    /// Radiated exterior monopole-proportional transfer `|i ω ρ U_out / U_bell|` scale
    /// normalized against open-bell unity `|H_u|` (`h_velocity.abs()`).
    pub transmission_mag: f64,
}

fn check_pos(val: f64, name: &str) -> Result<(), MuteError> {
    if !(val.is_finite() && val > 0.0) {
        return Err(MuteError::new(format!("{name} must be positive finite, got {val}")));
    }
    Ok(())
}

fn check_nonneg(val: f64, name: &str) -> Result<(), MuteError> {
    if !(val.is_finite() && val >= 0.0) {
        return Err(MuteError::new(format!("{name} must be finite non-negative, got {val}")));
    }
    Ok(())
}

fn check_unit(val: f64, name: &str) -> Result<(), MuteError> {
    if !(val.is_finite() && (0.0..=1.0).contains(&val)) {
        return Err(MuteError::new(format!("{name} must be in [0, 1], got {val}")));
    }
    Ok(())
}

fn check_gas_omega(gas: &GasState, omega: f64) -> Result<(), MuteError> {
    check_pos(omega, "omega")?;
    check_pos(gas.density, "gas.density")?;
    check_pos(gas.sound_speed, "gas.sound_speed")?;
    check_nonneg(gas.dynamic_viscosity, "gas.dynamic_viscosity")?;
    if !(gas.gamma.is_finite() && gas.gamma >= 1.0) {
        return Err(MuteError::new("gas.gamma must be finite >= 1.0"));
    }
    check_pos(gas.prandtl, "gas.prandtl")?;
    Ok(())
}

/// Passive parallel combination `1 / (y_shunt + 1 / z_branch)`.
fn shunt_and_branch(y_shunt: C64, z_branch: C64) -> C64 {
    let y_total = y_shunt + z_branch.recip();
    let z = y_total.recip();
    // Clamp tiny IEEE negative-zero / -1e-16 roundoff only if physically nonnegative.
    C64::new(if z.re < 0.0 && z.re > -1e-12 * z.abs().max(1.0) { 0.0 } else { z.re }, z.im)
}

/// Cavity compliance admittance `Y = G_th(ω) - i ω V / (ρ c^2)` under `e^{-i ω t}`.
fn cavity_admittance(volume_m3: f64, wall_area_m2: f64, gas: &GasState, omega: f64, thermal_loss: bool) -> C64 {
    let c_ac = volume_m3 / (gas.density * gas.sound_speed * gas.sound_speed);
    let g_th = if thermal_loss && gas.dynamic_viscosity > 0.0 && wall_area_m2 > 0.0 {
        let nu = gas.dynamic_viscosity / gas.density;
        let delta_t = det::sqrt(2.0 * nu / (omega * gas.prandtl));
        // Classical Kirchhoff thermal boundary-layer conductance on a rigid cavity wall.
        (gas.gamma - 1.0) * omega * (wall_area_m2 * delta_t) / (2.0 * gas.density * gas.sound_speed * gas.sound_speed)
    } else {
        0.0
    };
    C64::new(g_th, -omega * c_ac)
}

/// Series impedance `Z = R_v(ω) - i ω L_ac` (under `e^{-i ω t}`) of a short acoustic
/// channel/slit (length `L_phys`, effective inertance length `L_eff`, area `A`,
/// wetted perimeter `P`) with viscous boundary-layer resistance.
fn channel_impedance(
    area_m2: f64,
    length_phys_m: f64,
    length_eff_m: f64,
    perimeter_m: f64,
    gas: &GasState,
    omega: f64,
    viscous_loss: bool,
) -> C64 {
    let l_ac = gas.density * length_eff_m / area_m2;
    let r_v = if viscous_loss && gas.dynamic_viscosity > 0.0 && length_phys_m > 0.0 {
        let rs = det::sqrt(0.5 * gas.density * gas.dynamic_viscosity * omega);
        rs * perimeter_m * length_phys_m / (area_m2 * area_m2)
    } else {
        0.0
    };
    C64::new(r_v, -omega * l_ac)
}

/// Hyperbolic tangent `tanh(a + i b)` for `a >= 0`, overflow-safe.
fn c_tanh(z: C64) -> C64 {
    let a = z.re;
    let b = z.im;
    if a > 20.0 {
        return C64::new(1.0, 0.0);
    }
    let e = det::exp(-2.0 * a);
    let (sin2, cos2) = det::sin_cos(2.0 * b);
    // tanh(z) = (1 - e^{-2a} e^{-2ib}) / (1 + e^{-2a} e^{-2ib})
    let num = C64::new(1.0 - e * cos2, e * sin2);
    let den = C64::new(1.0 + e * cos2, -e * sin2);
    num / den
}

/// Lossy 1-D cylindrical tube 2-port (`Z_in`, `U_out / U_in`) terminated by `z_end`.
fn cylindrical_tube_load(
    radius_m: f64,
    length_m: f64,
    z_end: C64,
    gas: &GasState,
    omega: f64,
    lossy: bool,
) -> (C64, C64) {
    let area = PI * radius_m * radius_m;
    let z0 = gas.density * gas.sound_speed / area;
    let k0 = omega / gas.sound_speed;
    let alpha = if lossy && gas.dynamic_viscosity > 0.0 {
        let nu = gas.dynamic_viscosity / gas.density;
        let factor = 1.0 + (gas.gamma - 1.0) / det::sqrt(gas.prandtl);
        (1.0 / (radius_m * gas.sound_speed)) * det::sqrt(0.5 * nu * omega) * factor
    } else {
        0.0
    };
    // Under `e^{-i ω t}`, an open short lossless pipe (`z_end = 0`) is mass-like (`Z_in ≈ -i ω ρ L / A`),
    // and a closed short pipe (`z_end = ∞`) is compliance-like (`Z_in ≈ +i Z_0 cot(k L)`), so `γ = α - i(k_0 + α)`.
    let gamma_l = C64::new(alpha * length_m, -(k0 + alpha) * length_m);
    let th = c_tanh(gamma_l);
    let z0_c = C64::new(z0, 0.0);
    let num = z_end + z0_c * th;
    let den = z0_c + z_end * th;
    let z_in = z0_c * (num / den);
    // U_out / U_in = 1 / (cosh(gL) + (Z_end / Z0) sinh(gL)) = sech(gL) / (1 + (Z_end/Z0) tanh(gL))
    let (sin_b, cos_b) = det::sin_cos(gamma_l.im);
    let ep = det::exp(-gamma_l.re);
    let ep2 = ep * ep;
    // 1 / cosh(a + ib) = 2 e^{-a} / (e^{ib} + e^{-2a} e^{-ib})
    let cosh_denom = C64::new((1.0 + ep2) * cos_b, (1.0 - ep2) * sin_b);
    let sech = C64::new(2.0 * ep, 0.0) / cosh_denom;
    let h_u = sech / (C64::new(1.0, 0.0) + (z_end / z0_c) * th);
    let re = if z_in.re < 0.0 && z_in.re > -1e-12 * z_in.abs().max(1.0) { 0.0 } else { z_in.re };
    (C64::new(re, z_in.im), h_u)
}

fn build_tabulated(
    omegas: &[f64],
    source_id: &str,
    mut eval_fn: impl FnMut(f64) -> Result<MuteEval, MuteError>,
) -> Result<TabulatedLoad, MuteError> {
    if omegas.len() < 2 {
        return Err(MuteError::new("need at least 2 frequency points for TabulatedLoad"));
    }
    let mut z = Vec::with_capacity(omegas.len());
    for &w in omegas {
        z.push(eval_fn(w)?.z_load);
    }
    Ok(TabulatedLoad::try_new(omegas.to_vec(), z, source_id, 1e-12)?)
}

/// Straight brass mute: cork-spaced annular gap shunted by trapped inner bell cavity.
#[derive(Debug, Clone, PartialEq)]
pub struct StraightMuteSpec {
    /// Trapped back-cavity volume behind the mute corks [m^3].
    pub back_volume_m3: f64,
    /// Approximate wetted wall area of back cavity [m^2].
    pub back_wall_area_m2: f64,
    /// Open annular cork-gap cross-sectional area [m^2].
    pub gap_area_m2: f64,
    /// Physical axial gap length [m].
    pub gap_length_m: f64,
    /// Wetted perimeter of the annular gap [m] (both inner & outer walls).
    pub gap_perimeter_m: f64,
    /// Extra end-correction length added to `gap_length_m` [m].
    pub gap_end_correction_m: f64,
    /// Enable thermoviscous wall/channel losses.
    pub include_losses: bool,
    pub provenance: String,
}

impl StraightMuteSpec {
    /// Nominal authored-estimate Bb trumpet aluminum straight mute (Backus 1976 scale).
    #[must_use]
    pub fn trumpet_nominal() -> Self {
        Self {
            back_volume_m3: 2.3e-4,       // ~230 cm^3 trapped bell volume
            back_wall_area_m2: 0.022,
            gap_area_m2: 1.05e-3,         // ~10.5 cm^2 annular cork bypass
            gap_length_m: 0.042,
            gap_perimeter_m: 0.42,
            gap_end_correction_m: 0.018,
            include_losses: true,
            provenance: "authored-estimate nominal trumpet straight mute (Backus 1976 scale)".into(),
        }
    }

    pub fn validate(&self) -> Result<(), MuteError> {
        check_pos(self.back_volume_m3, "back_volume_m3")?;
        check_nonneg(self.back_wall_area_m2, "back_wall_area_m2")?;
        check_pos(self.gap_area_m2, "gap_area_m2")?;
        check_pos(self.gap_length_m, "gap_length_m")?;
        check_pos(self.gap_perimeter_m, "gap_perimeter_m")?;
        check_nonneg(self.gap_end_correction_m, "gap_end_correction_m")?;
        Ok(())
    }

    pub fn evaluate(&self, gas: &GasState, omega: f64) -> Result<MuteEval, MuteError> {
        self.validate()?;
        check_gas_omega(gas, omega)?;
        let y_back = cavity_admittance(
            self.back_volume_m3,
            self.back_wall_area_m2,
            gas,
            omega,
            self.include_losses,
        );
        let z_gap = channel_impedance(
            self.gap_area_m2,
            self.gap_length_m,
            self.gap_length_m + self.gap_end_correction_m,
            self.gap_perimeter_m,
            gas,
            omega,
            self.include_losses,
        );
        let r_eq = det::sqrt(self.gap_area_m2 / PI);
        let z_rad = compact_radiation_impedance(Termination::FlangedOpen, gas, r_eq, omega)?;
        let z_branch = z_gap + z_rad;
        let z_load = shunt_and_branch(y_back, z_branch);
        let h_u = z_load / z_branch;
        Ok(MuteEval { z_load, h_velocity: h_u, transmission_mag: h_u.abs() })
    }

    pub fn to_tabulated_load(&self, gas: &GasState, omegas: &[f64]) -> Result<TabulatedLoad, MuteError> {
        build_tabulated(omegas, &self.provenance, |w| self.evaluate(gas, w))
    }
}

/// Cup mute: straight-mute annular stage feeding a secondary outer cup cavity
/// that radiates through a narrow rim-to-bell slit.
#[derive(Debug, Clone, PartialEq)]
pub struct CupMuteSpec {
    pub inner: StraightMuteSpec,
    /// Outer cup cavity volume [m^3].
    pub cup_volume_m3: f64,
    /// Wetted wall area of the cup cavity [m^2].
    pub cup_wall_area_m2: f64,
    /// Rim-to-bell exit slit area [m^2].
    pub rim_area_m2: f64,
    /// Axial rim slit length [m].
    pub rim_length_m: f64,
    /// Wetted rim slit perimeter [m].
    pub rim_perimeter_m: f64,
    /// Extra rim end-correction length [m].
    pub rim_end_correction_m: f64,
    pub provenance: String,
}

impl CupMuteSpec {
    /// Nominal authored-estimate Bb trumpet fiber/aluminum cup mute.
    #[must_use]
    pub fn trumpet_nominal() -> Self {
        Self {
            inner: StraightMuteSpec::trumpet_nominal(),
            cup_volume_m3: 3.6e-4,        // ~360 cm^3 cup enclosure
            cup_wall_area_m2: 0.032,
            rim_area_m2: 1.8e-3,          // ~18 cm^2 around bell rim
            rim_length_m: 0.024,
            rim_perimeter_m: 0.78,
            rim_end_correction_m: 0.015,
            provenance: "authored-estimate nominal trumpet cup mute (Sluchin & Causse 1991 scale)".into(),
        }
    }

    pub fn validate(&self) -> Result<(), MuteError> {
        self.inner.validate()?;
        check_pos(self.cup_volume_m3, "cup_volume_m3")?;
        check_nonneg(self.cup_wall_area_m2, "cup_wall_area_m2")?;
        check_pos(self.rim_area_m2, "rim_area_m2")?;
        check_pos(self.rim_length_m, "rim_length_m")?;
        check_pos(self.rim_perimeter_m, "rim_perimeter_m")?;
        check_nonneg(self.rim_end_correction_m, "rim_end_correction_m")?;
        Ok(())
    }

    pub fn evaluate(&self, gas: &GasState, omega: f64) -> Result<MuteEval, MuteError> {
        self.validate()?;
        check_gas_omega(gas, omega)?;
        let loss = self.inner.include_losses;
        let y_back = cavity_admittance(
            self.inner.back_volume_m3,
            self.inner.back_wall_area_m2,
            gas,
            omega,
            loss,
        );
        let z_gap = channel_impedance(
            self.inner.gap_area_m2,
            self.inner.gap_length_m,
            self.inner.gap_length_m + self.inner.gap_end_correction_m,
            self.inner.gap_perimeter_m,
            gas,
            omega,
            loss,
        );
        let y_cup = cavity_admittance(self.cup_volume_m3, self.cup_wall_area_m2, gas, omega, loss);
        let z_rim = channel_impedance(
            self.rim_area_m2,
            self.rim_length_m,
            self.rim_length_m + self.rim_end_correction_m,
            self.rim_perimeter_m,
            gas,
            omega,
            loss,
        );
        let r_eq = det::sqrt(self.rim_area_m2 / PI);
        let z_rad = compact_radiation_impedance(Termination::FlangedOpen, gas, r_eq, omega)?;
        let z_rim_branch = z_rim + z_rad;
        let z_stage2 = shunt_and_branch(y_cup, z_rim_branch);
        let z_stage1_branch = z_gap + z_stage2;
        let z_load = shunt_and_branch(y_back, z_stage1_branch);
        let h_u = (z_load / z_stage1_branch) * (z_stage2 / z_rim_branch);
        Ok(MuteEval { z_load, h_velocity: h_u, transmission_mag: h_u.abs() })
    }

    pub fn to_tabulated_load(&self, gas: &GasState, omegas: &[f64]) -> Result<TabulatedLoad, MuteError> {
        build_tabulated(omegas, &self.provenance, |w| self.evaluate(gas, w))
    }
}

/// Optional telescoping stem tube inserted in a Harmon (wah-wah) mute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarmonStemSpec {
    pub radius_m: f64,
    pub length_m: f64,
    /// Small flared cup volume at the outer tip of the stem [m^3].
    pub tip_cup_volume_m3: f64,
    /// Minimum uncovered palm-leakage area when hand closes over the stem (`open = 0`) [m^2].
    pub closed_gap_area_m2: f64,
    /// Effective slot length under the closing palm [m].
    pub closed_gap_length_m: f64,
}

/// Harmon (wah-wah) mute: full cork-sealed perimeter forcing all flow through
/// an internal cavity and either an open orifice (stem-out) or a stem tube
/// with optional hand-over-stem openness `open in [0, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonMuteSpec {
    /// Internal chamber volume [m^3].
    pub cavity_volume_m3: f64,
    /// Wetted wall area of internal chamber [m^2].
    pub cavity_wall_area_m2: f64,
    /// Front aperture radius when stem is removed [m].
    pub orifice_radius_m: f64,
    /// Aperture wall thickness [m].
    pub orifice_thickness_m: f64,
    /// End-correction multiplier times `orifice_radius_m` (classic circular hole `≈ 1.7`).
    pub end_correction_factor: f64,
    /// Optional inserted stem tube (`None` = stem-out Miles Davis configuration).
    pub stem: Option<HarmonStemSpec>,
    pub include_losses: bool,
    pub include_radiation: bool,
    pub provenance: String,
}

impl HarmonMuteSpec {
    /// Nominal authored-estimate Bb trumpet Harmon mute (stem-out).
    #[must_use]
    pub fn trumpet_stem_out() -> Self {
        Self {
            cavity_volume_m3: 4.8e-4,     // ~480 cm^3 aluminum chamber
            cavity_wall_area_m2: 0.036,
            orifice_radius_m: 0.011,      // 22 mm aperture
            orifice_thickness_m: 0.002,
            end_correction_factor: 1.7,
            stem: None,
            include_losses: true,
            include_radiation: true,
            provenance: "authored-estimate nominal trumpet Harmon mute stem-out".into(),
        }
    }

    /// Nominal authored-estimate Bb trumpet Harmon mute with telescoping stem inserted.
    #[must_use]
    pub fn trumpet_stem_in() -> Self {
        let mut s = Self::trumpet_stem_out();
        s.stem = Some(HarmonStemSpec {
            radius_m: 0.0085,
            length_m: 0.085,
            tip_cup_volume_m3: 2.2e-5,
            closed_gap_area_m2: 2.5e-5,
            closed_gap_length_m: 0.014,
        });
        s.provenance = "authored-estimate nominal trumpet Harmon mute stem-in".into();
        s
    }

    /// Analytic lossless stem-out Helmholtz resonance `f_H = (c / 2π) sqrt(A / (V L_eff))` [Hz].
    #[must_use]
    pub fn analytic_helmholtz_hz(&self, sound_speed_m_s: f64) -> f64 {
        let a = PI * self.orifice_radius_m * self.orifice_radius_m;
        let l_eff = self.orifice_thickness_m + self.end_correction_factor * self.orifice_radius_m;
        (sound_speed_m_s / TAU) * det::sqrt(a / (self.cavity_volume_m3 * l_eff))
    }

    pub fn validate(&self) -> Result<(), MuteError> {
        check_pos(self.cavity_volume_m3, "cavity_volume_m3")?;
        check_nonneg(self.cavity_wall_area_m2, "cavity_wall_area_m2")?;
        check_pos(self.orifice_radius_m, "orifice_radius_m")?;
        check_nonneg(self.orifice_thickness_m, "orifice_thickness_m")?;
        check_nonneg(self.end_correction_factor, "end_correction_factor")?;
        if self.orifice_thickness_m + self.end_correction_factor * self.orifice_radius_m <= 0.0 {
            return Err(MuteError::new("effective orifice length must be > 0"));
        }
        if let Some(stem) = self.stem {
            check_pos(stem.radius_m, "stem.radius_m")?;
            check_pos(stem.length_m, "stem.length_m")?;
            check_pos(stem.tip_cup_volume_m3, "stem.tip_cup_volume_m3")?;
            check_pos(stem.closed_gap_area_m2, "stem.closed_gap_area_m2")?;
            check_pos(stem.closed_gap_length_m, "stem.closed_gap_length_m")?;
            let a_stem = PI * stem.radius_m * stem.radius_m;
            if stem.closed_gap_area_m2 > a_stem {
                return Err(MuteError::new(
                    "stem.closed_gap_area_m2 must be <= stem cross-sectional area",
                ));
            }
        }
        Ok(())
    }

    /// Evaluate at `omega` [rad/s] and hand-over-stem openness `hand_open in [0, 1]`
    /// (ignored when `stem` is `None`).
    pub fn evaluate(&self, gas: &GasState, omega: f64, hand_open: f64) -> Result<MuteEval, MuteError> {
        self.validate()?;
        check_gas_omega(gas, omega)?;
        check_unit(hand_open, "hand_open")?;
        let y_cav = cavity_admittance(
            self.cavity_volume_m3,
            self.cavity_wall_area_m2,
            gas,
            omega,
            self.include_losses,
        );
        if let Some(stem) = self.stem {
            let z_rad_open = if self.include_radiation {
                compact_radiation_impedance(Termination::FlangedOpen, gas, stem.radius_m, omega)?
            } else {
                C64::new(0.0, 0.0)
            };
            let a_stem = PI * stem.radius_m * stem.radius_m;
            let (z_end, h_tip) = if hand_open >= 1.0 {
                (z_rad_open, C64::new(1.0, 0.0))
            } else {
                let blend = hand_open * hand_open;
                let a_exit = stem.closed_gap_area_m2 + (a_stem - stem.closed_gap_area_m2) * blend;
                let l_exit = stem.closed_gap_length_m * (1.0 - hand_open) + 0.002;
                let r_exit = det::sqrt(a_exit / PI);
                let z_slot = channel_impedance(
                    a_exit,
                    l_exit,
                    l_exit + 0.85 * r_exit * (1.0 - hand_open),
                    TAU * r_exit,
                    gas,
                    omega,
                    self.include_losses,
                );
                let z_rad_exit = if self.include_radiation {
                    compact_radiation_impedance(Termination::FlangedOpen, gas, r_exit, omega)?
                } else {
                    C64::new(0.0, 0.0)
                };
                let y_tip = cavity_admittance(
                    stem.tip_cup_volume_m3 * (1.0 - 0.85 * hand_open),
                    0.0,
                    gas,
                    omega,
                    false,
                );
                let zb = z_slot + z_rad_exit;
                let z_cov = shunt_and_branch(y_tip, zb);
                let z_mix = z_cov.scale(1.0 - blend) + z_rad_open.scale(blend);
                let h_cov = z_cov / zb;
                let h_mix = h_cov.scale(1.0 - blend) + C64::new(blend, 0.0);
                (z_mix, h_mix)
            };
            let (z_stem_in, h_stem) =
                cylindrical_tube_load(stem.radius_m, stem.length_m, z_end, gas, omega, self.include_losses);
            let z_load = shunt_and_branch(y_cav, z_stem_in);
            let h_u = (z_load / z_stem_in) * h_stem * h_tip;
            return Ok(MuteEval { z_load, h_velocity: h_u, transmission_mag: h_u.abs() });
        }

        let area = PI * self.orifice_radius_m * self.orifice_radius_m;
        let l_eff = self.orifice_thickness_m + self.end_correction_factor * self.orifice_radius_m;
        let z_orifice = channel_impedance(
            area,
            self.orifice_thickness_m,
            l_eff,
            TAU * self.orifice_radius_m,
            gas,
            omega,
            self.include_losses,
        );
        let z_rad = if self.include_radiation {
            compact_radiation_impedance(Termination::FlangedOpen, gas, self.orifice_radius_m, omega)?
        } else {
            C64::new(0.0, 0.0)
        };
        let z_branch = z_orifice + z_rad;
        let z_load = shunt_and_branch(y_cav, z_branch);
        let h_u = z_load / z_branch;
        Ok(MuteEval { z_load, h_velocity: h_u, transmission_mag: h_u.abs() })
    }

    pub fn to_tabulated_load(
        &self,
        gas: &GasState,
        omegas: &[f64],
        hand_open: f64,
    ) -> Result<TabulatedLoad, MuteError> {
        build_tabulated(omegas, &self.provenance, |w| self.evaluate(gas, w, hand_open))
    }
}

/// Moving plunger mute (trumpet/trombone) or right hand-in-bell (French horn)
/// parameterized by continuous openness `open in [0, 1]` (`0` = tightest covered
/// / stopped position, `1` = fully open bell).
#[derive(Debug, Clone, PartialEq)]
pub struct HandBellSpec {
    /// Open bell rim radius [m].
    pub bell_radius_m: f64,
    /// Trapped front-bell pocket volume when fully covered (`open = 0`) [m^3].
    pub covered_pocket_volume_m3: f64,
    /// Minimum exit slot area when fully covered/stopped (`open = 0`) [m^2].
    pub covered_slot_area_m2: f64,
    /// Effective radial palm/plunger-rim slot length when covered [m].
    pub covered_slot_length_m: f64,
    /// Open-bell radiation model (`FlangedOpen` or `UnflangedOpen`).
    pub open_termination: Termination,
    pub include_losses: bool,
    pub provenance: String,
}

impl HandBellSpec {
    /// Nominal authored-estimate Bb trumpet rubber plunger mute (`r_bell = 61.12 mm`).
    #[must_use]
    pub fn trumpet_plunger() -> Self {
        Self {
            bell_radius_m: 0.061_12,
            covered_pocket_volume_m3: 2.8e-4,
            covered_slot_area_m2: 4.5e-4,  // narrow ~4.5 cm^2 crescent opening
            covered_slot_length_m: 0.032,
            open_termination: Termination::FlangedOpen,
            include_losses: true,
            provenance: "authored-estimate nominal trumpet plunger bell load".into(),
        }
    }

    /// Nominal authored-estimate French horn hand-in-bell (`r_bell = 155 mm`,
    /// `open = 0` stopped brassy position -> `open ≈ 0.45` normal cupped hand -> `open = 1` open).
    #[must_use]
    pub fn horn_hand_in_bell() -> Self {
        Self {
            bell_radius_m: 0.155,
            covered_pocket_volume_m3: 1.4e-3,
            covered_slot_area_m2: 1.2e-3,
            covered_slot_length_m: 0.065,
            open_termination: Termination::FlangedOpen,
            include_losses: true,
            provenance: "authored-estimate French horn moving hand-in-bell (Dell et al. 2010 scale)".into(),
        }
    }

    pub fn validate(&self) -> Result<(), MuteError> {
        check_pos(self.bell_radius_m, "bell_radius_m")?;
        check_pos(self.covered_pocket_volume_m3, "covered_pocket_volume_m3")?;
        check_pos(self.covered_slot_area_m2, "covered_slot_area_m2")?;
        check_pos(self.covered_slot_length_m, "covered_slot_length_m")?;
        let a_bell = PI * self.bell_radius_m * self.bell_radius_m;
        if self.covered_slot_area_m2 >= a_bell {
            return Err(MuteError::new("covered_slot_area_m2 must be strictly less than open bell area"));
        }
        Ok(())
    }

    pub fn evaluate(&self, gas: &GasState, omega: f64, open: f64) -> Result<MuteEval, MuteError> {
        self.validate()?;
        check_gas_omega(gas, omega)?;
        check_unit(open, "open")?;
        let z_open = compact_radiation_impedance(self.open_termination, gas, self.bell_radius_m, omega)?;
        if open >= 1.0 {
            return Ok(MuteEval { z_load: z_open, h_velocity: C64::new(1.0, 0.0), transmission_mag: 1.0 });
        }
        let a_bell = PI * self.bell_radius_m * self.bell_radius_m;
        let s = open * open;
        let a_slot = self.covered_slot_area_m2 + (a_bell - self.covered_slot_area_m2) * s;
        let l_slot = self.covered_slot_length_m * (1.0 - open) + 0.002;
        let r_slot = det::sqrt(a_slot / PI);
        let z_slot = channel_impedance(
            a_slot,
            l_slot,
            l_slot + 0.85 * r_slot * (1.0 - open),
            TAU * r_slot,
            gas,
            omega,
            self.include_losses,
        );
        let z_rad_slot = compact_radiation_impedance(self.open_termination, gas, r_slot, omega)?;
        let v_pocket = self.covered_pocket_volume_m3 * (1.0 - 0.92 * open);
        let wall_area = 2.0 * PI * self.bell_radius_m * l_slot;
        let y_pocket = cavity_admittance(v_pocket, wall_area, gas, omega, self.include_losses);
        let z_branch = z_slot + z_rad_slot;
        let z_cov = shunt_and_branch(y_pocket, z_branch);
        let h_cov = z_cov / z_branch;
        // Convex interpolation guarantees strict passivity (`Re(Z) >= 0`) and exact open-bell limit at `open = 1`.
        let z_load = z_cov.scale(1.0 - s) + z_open.scale(s);
        let h_u = h_cov.scale(1.0 - s) + C64::new(s, 0.0);
        Ok(MuteEval { z_load, h_velocity: h_u, transmission_mag: h_u.abs() })
    }

    pub fn to_tabulated_load(
        &self,
        gas: &GasState,
        omegas: &[f64],
        open: f64,
    ) -> Result<TabulatedLoad, MuteError> {
        build_tabulated(omegas, &self.provenance, |w| self.evaluate(gas, w, open))
    }
}

/// Pre-baked passivity-preserving moving bell-load grid over `open in [0, 1]`.
/// Uses convex linear interpolation between adjacent baked `Z_load(ω)` slices,
/// preserving `Re(Z) >= 0` everywhere without unstable pole crossings.
#[derive(Debug, Clone)]
pub struct MovingBellLoad {
    omegas: Vec<f64>,
    open_grid: Vec<f64>,
    /// Row-major `[open_idx][omega_idx]`.
    z_rows: Vec<Vec<C64>>,
    provenance: String,
}

impl MovingBellLoad {
    pub fn bake_hand_bell(
        spec: &HandBellSpec,
        gas: &GasState,
        omegas: &[f64],
        open_steps: usize,
    ) -> Result<Self, MuteError> {
        spec.validate()?;
        if omegas.len() < 2 {
            return Err(MuteError::new("need at least 2 omega samples"));
        }
        if open_steps < 2 {
            return Err(MuteError::new("open_steps must be >= 2"));
        }
        let mut open_grid = Vec::with_capacity(open_steps);
        let mut z_rows = Vec::with_capacity(open_steps);
        for k in 0..open_steps {
            let open = (k as f64) / ((open_steps - 1) as f64);
            open_grid.push(open);
            let mut row = Vec::with_capacity(omegas.len());
            for &w in omegas {
                row.push(spec.evaluate(gas, w, open)?.z_load);
            }
            z_rows.push(row);
        }
        Ok(Self {
            omegas: omegas.to_vec(),
            open_grid,
            z_rows,
            provenance: spec.provenance.clone(),
        })
    }

    /// Interpolate a strictly passive `TabulatedLoad` at any `open in [0, 1]`.
    pub fn load_at(&self, open: f64) -> Result<TabulatedLoad, MuteError> {
        check_unit(open, "open")?;
        let n = self.open_grid.len();
        let pos = open * ((n - 1) as f64);
        let i0 = (pos.floor() as usize).min(n - 2);
        let frac = (pos - (i0 as f64)).clamp(0.0, 1.0);
        let r0 = &self.z_rows[i0];
        let r1 = &self.z_rows[i0 + 1];
        let mut z = Vec::with_capacity(self.omegas.len());
        for j in 0..self.omegas.len() {
            z.push(r0[j].scale(1.0 - frac) + r1[j].scale(frac));
        }
        Ok(TabulatedLoad::try_new(self.omegas.clone(), z, &self.provenance, 1e-12)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Duct, LossModel, Segment, input_impedance_tabulated};
    use fs_material::gas::GasSpec;

    fn air() -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap()
    }

    fn freq_grid(lo_hz: f64, hi_hz: f64, count: usize) -> Vec<f64> {
        (0..count)
            .map(|i| {
                let u = (i as f64) / ((count - 1) as f64);
                TAU * lo_hz * det::pow(hi_hz / lo_hz, u)
            })
            .collect()
    }

    #[test]
    fn all_mutes_are_strictly_passive_and_admit_tabulated_load() {
        let gas = air();
        let omegas = freq_grid(20.0, 16_000.0, 64);
        let z0_ref = gas.density * gas.sound_speed / (PI * 0.061_12 * 0.061_12);

        let straight = StraightMuteSpec::trumpet_nominal();
        let cup = CupMuteSpec::trumpet_nominal();
        let h_out = HarmonMuteSpec::trumpet_stem_out();
        let h_in = HarmonMuteSpec::trumpet_stem_in();
        let plunger = HandBellSpec::trumpet_plunger();
        let horn_hand = HandBellSpec::horn_hand_in_bell();
        let horn_omega_max = TAU * 9_500.0; // ka <= 27.0 < FLANGED_MAX_KA (28.0) for r = 0.155 m

        for &w in &omegas {
            let mut evals = vec![
                straight.evaluate(&gas, w).unwrap(),
                cup.evaluate(&gas, w).unwrap(),
                h_out.evaluate(&gas, w, 1.0).unwrap(),
                h_in.evaluate(&gas, w, 0.0).unwrap(),
                h_in.evaluate(&gas, w, 0.5).unwrap(),
                h_in.evaluate(&gas, w, 1.0).unwrap(),
                plunger.evaluate(&gas, w, 0.0).unwrap(),
                plunger.evaluate(&gas, w, 0.4).unwrap(),
                plunger.evaluate(&gas, w, 1.0).unwrap(),
            ];
            if w <= horn_omega_max {
                evals.push(horn_hand.evaluate(&gas, w, 0.1).unwrap());
                evals.push(horn_hand.evaluate(&gas, w, 0.5).unwrap());
            }
            for ev in evals {
                assert!(ev.z_load.re.is_finite() && ev.z_load.im.is_finite());
                assert!(ev.z_load.re >= 0.0, "passivity failed: {:?}", ev.z_load);
                let refl = (ev.z_load - C64::new(z0_ref, 0.0)) / (ev.z_load + C64::new(z0_ref, 0.0));
                assert!(refl.abs() <= 1.0 + 1e-12, "|R|={}", refl.abs());
            }
        }

        // Strict fs-duct TabulatedLoad admission succeeds on every mute.
        assert!(straight.to_tabulated_load(&gas, &omegas).is_ok());
        assert!(cup.to_tabulated_load(&gas, &omegas).is_ok());
        assert!(h_out.to_tabulated_load(&gas, &omegas, 1.0).is_ok());
        assert!(h_in.to_tabulated_load(&gas, &omegas, 0.35).is_ok());
        let grid = MovingBellLoad::bake_hand_bell(&plunger, &gas, &omegas, 9).unwrap();
        for open in [0.0, 0.123, 0.5, 0.876, 1.0] {
            assert!(grid.load_at(open).is_ok());
        }
    }

    #[test]
    fn harmon_stem_out_matches_analytic_helmholtz_resonance() {
        let gas = air();
        let mut h = HarmonMuteSpec::trumpet_stem_out();
        h.include_losses = false;
        h.include_radiation = false;
        let f_h = h.analytic_helmholtz_hz(gas.sound_speed);
        let w_below = TAU * f_h * (1.0 - 1e-6);
        let w_above = TAU * f_h * (1.0 + 1e-6);
        let z_below = h.evaluate(&gas, w_below, 1.0).unwrap().z_load;
        let z_above = h.evaluate(&gas, w_above, 1.0).unwrap().z_load;
        // Parallel L-C resonance under `e^{-i ω t}`: reactance flips sign from -inf
        // (mass-like / inductive below f_H) to +inf (compliance-like / capacitive above f_H).
        assert!(z_below.im < 0.0 && z_above.im > 0.0, "below={:?}, above={:?}", z_below, z_above);
        assert!(z_below.im.abs() > 1e8 && z_above.im.abs() > 1e8);

        // Verify radiation end-correction mass reactance adds coherently (`Im < 0`) with channel inertance.
        let z_rad = compact_radiation_impedance(Termination::FlangedOpen, &gas, h.orifice_radius_m, TAU * 100.0).unwrap();
        let z_gap = channel_impedance(
            PI * h.orifice_radius_m * h.orifice_radius_m,
            h.orifice_thickness_m,
            h.orifice_thickness_m,
            TAU * h.orifice_radius_m,
            &gas,
            TAU * 100.0,
            false,
        );
        assert!(z_rad.im < 0.0 && z_gap.im < 0.0, "expected coherent e^{{-iwt}} sign: z_rad={z_rad:?}, z_gap={z_gap:?}");
        assert!((z_gap + z_rad).im < z_gap.im && (z_gap + z_rad).im < z_rad.im);
    }

    #[test]
    fn cup_mute_attenuates_highs_relative_to_straight_and_plunger_shifts_duct_resonance() {
        let gas = air();
        let straight = StraightMuteSpec::trumpet_nominal();
        let cup = CupMuteSpec::trumpet_nominal();
        for f_hz in [3000.0, 5000.0, 8000.0] {
            let w = TAU * f_hz;
            let t_s = straight.evaluate(&gas, w).unwrap().transmission_mag;
            let t_c = cup.evaluate(&gas, w).unwrap().transmission_mag;
            assert!(t_c < t_s, "expected cup < straight at {f_hz} Hz: cup={t_c}, straight={t_s}");
        }

        // Open plunger matches compact flanged radiation impedance verbatim.
        let plunger = HandBellSpec::trumpet_plunger();
        let w_chk = TAU * 650.0;
        let z_p1 = plunger.evaluate(&gas, w_chk, 1.0).unwrap().z_load;
        let z_open = compact_radiation_impedance(Termination::FlangedOpen, &gas, plunger.bell_radius_m, w_chk).unwrap();
        assert!((z_p1 - z_open).abs() <= 1e-12);

        // Coupled 1.4 m flaring duct exhibits real emergent resonance peak shift when plunger closes.
        let duct = Duct {
            segments: vec![
                Segment::Cylinder { radius: 0.005_83, length: 1.05 },
                Segment::Cone {
                    inlet_radius: 0.005_83,
                    outlet_radius: plunger.bell_radius_m,
                    length: 0.35,
                },
            ],
        };
        let omegas = freq_grid(180.0, 420.0, 241);
        let tab_open = plunger.to_tabulated_load(&gas, &omegas, 1.0).unwrap();
        let tab_closed = plunger.to_tabulated_load(&gas, &omegas, 0.05).unwrap();
        let peak_hz = |tab: &TabulatedLoad| -> f64 {
            let mut best = (0.0_f64, 0.0_f64);
            for &w in &omegas {
                let mag = input_impedance_tabulated(&duct, &gas, w, LossModel::Bessel, tab, None)
                    .unwrap()
                    .impedance
                    .abs();
                if mag > best.1 {
                    best = (w / TAU, mag);
                }
            }
            best.0
        };
        let f_open = peak_hz(&tab_open);
        let f_closed = peak_hz(&tab_closed);
        assert!(
            (f_open - f_closed).abs() > 1.0,
            "expected physical bell-loading pitch shift: open={f_open} Hz, closed={f_closed} Hz"
        );
    }

    #[test]
    fn harmon_stem_in_closing_hand_shifts_transmission_peak_down() {
        let gas = air();
        let h_in = HarmonMuteSpec::trumpet_stem_in();
        let mut t_open_hi = 0.0;
        let mut t_closed_hi = 0.0;
        for k in 0..40 {
            let f = 1500.0 + (k as f64) * 100.0;
            let w = TAU * f;
            t_open_hi += h_in.evaluate(&gas, w, 1.0).unwrap().transmission_mag;
            t_closed_hi += h_in.evaluate(&gas, w, 0.05).unwrap().transmission_mag;
        }
        assert!(
            t_closed_hi < t_open_hi * 0.7,
            "covering Harmon stem should dim upper band: closed={t_closed_hi}, open={t_open_hi}"
        );
    }

    #[test]
    fn fail_closed_refusals() {
        let gas = air();
        let p = HandBellSpec::trumpet_plunger();
        assert!(p.evaluate(&gas, TAU * 440.0, -0.1).is_err());
        assert!(p.evaluate(&gas, TAU * 440.0, 1.1).is_err());
        assert!(p.evaluate(&gas, 0.0, 0.5).is_err());
        let mut bad = StraightMuteSpec::trumpet_nominal();
        bad.back_volume_m3 = 0.0;
        assert!(bad.validate().is_err());
        // Above fs-duct's FLANGED_MAX_KA = 28.0 ceiling (r = 0.155 m, 16 kHz => ka ~ 45.4), fail closed.
        let horn = HandBellSpec::horn_hand_in_bell();
        assert!(horn.evaluate(&gas, TAU * 16_000.0, 0.5).is_err());
        // Harmon stem closed gap area larger than stem bore area must refuse.
        let mut bad_h = HarmonMuteSpec::trumpet_stem_in();
        bad_h.stem.as_mut().unwrap().closed_gap_area_m2 = 1.0;
        assert!(bad_h.validate().is_err());
    }
}
