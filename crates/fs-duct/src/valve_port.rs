//! Physical half-valve moving-port constriction resistance, transient port
//! turbulence, and mechanical felt-stop click for brass slurs
//! (bead `frankensim-brass-realism-qbn7x.7`).
//!
//! Models what physically happens while a piston or rotary brass valve travels
//! across `u ∈ [0, 1]` (`0` = fully up / straight main path, `1` = fully down /
//! crook loop engaged):
//! - Exact **circular-lens overlap area** `A(u)` between a moving cylindrical
//!   port and the stationary valve-casing bore (`2 r^2 acos(d / 2r) - ...`).
//! - Quasi-steady **Borda–Carnot expansion pressure drop**
//!   `ΔP = (ρ / 2) * ((1 / A_eff) - (1 / A_bore))^2 * U |U|` (strictly passive:
//!   `U * ΔP >= 0`, identically zero at `u = 0` and `u = 1`).
//! - Linearized **small-signal transient acoustic resistance & inertance** for
//!   frequency-domain / impedance damping inspection during half-valve travel.
//! - Deterministic seeded **port constriction turbulence noise** scaled by the
//!   instantaneous port pressure drop `|ΔP_port|` (identically zero at resting
//!   stops `u = 0` and `u = 1`).
//! - Strictly energy-bounded **mechanical felt-stop bottoming impulse** when
//!   the piston hits its travel stop (`E_stop <= 0.5 m_piston v_piston^2`).

#![allow(missing_docs)]

use core::f64::consts::{PI, TAU};
use fs_math::det;

/// Fail-closed validation error for moving valve-port models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValvePortError {
    pub detail: String,
}

impl ValvePortError {
    fn new(detail: impl Into<String>) -> Self {
        Self { detail: detail.into() }
    }
}

impl core::fmt::Display for ValvePortError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for ValvePortError {}

/// Exact intersection area [m^2] of two equal circles of radius `r` [m] whose
/// centers are separated by distance `center_sep_m >= 0`.
#[must_use]
pub fn circular_lens_overlap_area(radius_m: f64, center_sep_m: f64) -> f64 {
    if !(radius_m > 0.0 && radius_m.is_finite() && center_sep_m.is_finite()) {
        return 0.0;
    }
    let d = center_sep_m.abs();
    let diam = 2.0 * radius_m;
    if d <= 0.0 {
        return PI * radius_m * radius_m;
    }
    if d >= diam {
        return 0.0;
    }
    let q = (d / diam).clamp(0.0, 1.0);
    let r2 = radius_m * radius_m;
    2.0 * r2 * det::acos(q) - 0.5 * d * det::sqrt((diam * diam - d * d).max(0.0))
}

/// Physical geometry of one piston or rotary brass valve casing port pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValvePortSpec {
    /// Bore & port radius `r` [m] (e.g. `0.00583` for Bach 180S37 11.66 mm ML trumpet).
    pub bore_radius_m: f64,
    /// Full center-to-center valve stroke `S` [m] (typically `~2.2..3.0 * r`).
    pub stroke_m: f64,
    /// Axial port wall thickness [m] used for transient inertance estimate.
    pub wall_thickness_m: f64,
    /// Minimum radial clearance leakage area fraction `in [1e-5, 0.25]` (prevents division by zero when dead-center occluded).
    pub clearance_fraction: f64,
    /// Vena-contracta discharge coefficient `C_d in (0, 1]` (typical sharp port `~0.62–0.75`).
    pub discharge_coeff: f64,
    /// Dimensionless turbulence dipole coupling fraction `xi >= 0` (Verge/Oldham scale, e.g. `1e-3`).
    pub noise_fraction: f64,
    /// Piston/rotor assembly mass [kg] for felt-stop click energy bound.
    pub moving_mass_kg: f64,
    /// Bottoming felt stiffness [N/m].
    pub felt_stiffness_n_m: f64,
    /// Bottoming felt damping ratio `zeta in (0, 1]`.
    pub felt_damping_ratio: f64,
}

impl ValvePortSpec {
    /// Nominal authored-estimate Bach 180S37 ML trumpet piston valve (`11.66 mm` bore).
    #[must_use]
    pub const fn trumpet_ml_piston() -> Self {
        Self {
            bore_radius_m: 0.005_83,
            stroke_m: 0.015_5,
            wall_thickness_m: 0.001_6,
            clearance_fraction: 0.015,
            discharge_coeff: 0.68,
            noise_fraction: 1.5e-3,
            moving_mass_kg: 0.014,
            felt_stiffness_n_m: 2.2e4,
            felt_damping_ratio: 0.45,
        }
    }

    /// Full bore cross-sectional area `A_bore = pi r^2` [m^2].
    #[must_use]
    pub fn bore_area_m2(&self) -> f64 {
        PI * self.bore_radius_m * self.bore_radius_m
    }

    pub fn validate(&self) -> Result<(), ValvePortError> {
        if !(self.bore_radius_m.is_finite() && self.bore_radius_m > 0.0) {
            return Err(ValvePortError::new("bore_radius_m must be positive finite"));
        }
        if !(self.stroke_m.is_finite() && self.stroke_m >= 2.0 * self.bore_radius_m) {
            return Err(ValvePortError::new("stroke_m must be >= 2 * bore_radius_m"));
        }
        if !(self.wall_thickness_m.is_finite() && self.wall_thickness_m > 0.0) {
            return Err(ValvePortError::new("wall_thickness_m must be positive finite"));
        }
        if !(self.clearance_fraction.is_finite()
            && self.clearance_fraction >= 1e-5
            && self.clearance_fraction <= 0.25)
        {
            return Err(ValvePortError::new("clearance_fraction must be in [1e-5, 0.25]"));
        }
        if !(self.discharge_coeff.is_finite() && self.discharge_coeff > 0.0 && self.discharge_coeff <= 1.0) {
            return Err(ValvePortError::new("discharge_coeff must be in (0, 1]"));
        }
        if !(self.noise_fraction.is_finite() && self.noise_fraction >= 0.0) {
            return Err(ValvePortError::new("noise_fraction must be finite non-negative"));
        }
        if !(self.moving_mass_kg.is_finite() && self.moving_mass_kg > 0.0) {
            return Err(ValvePortError::new("moving_mass_kg must be positive finite"));
        }
        if !(self.felt_stiffness_n_m.is_finite() && self.felt_stiffness_n_m > 0.0) {
            return Err(ValvePortError::new("felt_stiffness_n_m must be positive finite"));
        }
        if !(self.felt_damping_ratio.is_finite()
            && self.felt_damping_ratio > 0.0
            && self.felt_damping_ratio <= 1.0)
        {
            return Err(ValvePortError::new("felt_damping_ratio must be in (0, 1]"));
        }
        Ok(())
    }

    /// Evaluate overlap areas `[A_main, A_crook]` [m^2] at normalized travel `u in [0, 1]`.
    pub fn overlap_areas_m2(&self, travel: f64) -> Result<(f64, f64), ValvePortError> {
        self.validate()?;
        if !(travel.is_finite() && (0.0..=1.0).contains(&travel)) {
            return Err(ValvePortError::new("travel must be in [0, 1]"));
        }
        let d_main = travel * self.stroke_m;
        let d_crook = (1.0 - travel) * self.stroke_m;
        let a_main = circular_lens_overlap_area(self.bore_radius_m, d_main);
        let a_crook = circular_lens_overlap_area(self.bore_radius_m, d_crook);
        Ok((a_main, a_crook))
    }

    /// Combined parallel port area `A_total(u)` floored by casing clearance, and
    /// effective vena-contracta jet area `A_eff(u)` (equals `A_bore` identically at `u ∈ {0, 1}`).
    pub fn effective_area_m2(&self, travel: f64) -> Result<f64, ValvePortError> {
        let (a_main, a_crook) = self.overlap_areas_m2(travel)?;
        let a_bore = self.bore_area_m2();
        if travel == 0.0 || travel == 1.0 {
            return Ok(a_bore);
        }
        let a_min = self.clearance_fraction * a_bore;
        let raw = (a_main + a_crook).min(a_bore).max(a_min);
        // Smoothly lift discharge contraction from `C_d` (constricted) to `1.0` (flush open bore).
        let open_frac = (raw / a_bore).clamp(0.0, 1.0);
        let cd_eff = self.discharge_coeff + (1.0 - self.discharge_coeff) * open_frac * open_frac;
        Ok((cd_eff * raw).min(a_bore).max(a_min * self.discharge_coeff))
    }

    /// Quasi-steady Borda–Carnot expansion pressure drop `ΔP` [Pa] for signed
    /// volume flow `flow_m3_s` [m^3/s] and gas density `rho_kg_m3` [kg/m^3].
    /// Strictly passive (`flow_m3_s * dp >= 0`) and identically `0` at `u ∈ {0, 1}`.
    pub fn pressure_drop_pa(
        &self,
        travel: f64,
        flow_m3_s: f64,
        rho_kg_m3: f64,
    ) -> Result<f64, ValvePortError> {
        if !(flow_m3_s.is_finite() && rho_kg_m3.is_finite() && rho_kg_m3 > 0.0) {
            return Err(ValvePortError::new("flow must be finite and rho > 0"));
        }
        let a_eff = self.effective_area_m2(travel)?;
        let a_bore = self.bore_area_m2();
        if a_eff >= a_bore {
            return Ok(0.0);
        }
        let inv_diff = (1.0 / a_eff) - (1.0 / a_bore);
        Ok(0.5 * rho_kg_m3 * inv_diff * inv_diff * flow_m3_s * flow_m3_s.abs())
    }

    /// Excess transient acoustic series inertance `ΔL(u)` [kg/m^4] (`0` at resting stops).
    pub fn excess_inertance(&self, travel: f64, rho_kg_m3: f64) -> Result<f64, ValvePortError> {
        if !(rho_kg_m3.is_finite() && rho_kg_m3 > 0.0) {
            return Err(ValvePortError::new("rho must be positive finite"));
        }
        let a_eff = self.effective_area_m2(travel)?;
        let a_bore = self.bore_area_m2();
        if a_eff >= a_bore {
            return Ok(0.0);
        }
        let r_eff = det::sqrt(a_eff / PI);
        let l_eff = self.wall_thickness_m + 1.6 * r_eff * (1.0 - det::sqrt(a_eff / a_bore));
        Ok(rho_kg_m3 * l_eff * ((1.0 / a_eff) - (1.0 / a_bore)))
    }

    /// Linearized small-signal tangent acoustic series resistance
    /// `R_turb = d(ΔP)/dU|_{U_rms} = ρ (1/A_eff - 1/A_bore)^2 U_rms` [Pa s / m^3]
    /// plus a continuous viscous floor `max(R_poiseuille, R_boundary_layer)`.
    /// Strictly `0` at resting stops `u ∈ {0, 1}`.
    pub fn series_resistance(
        &self,
        travel: f64,
        u_rms_m3_s: f64,
        rho_kg_m3: f64,
        mu_pa_s: f64,
        omega_rad_s: f64,
    ) -> Result<f64, ValvePortError> {
        if !(u_rms_m3_s.is_finite()
            && u_rms_m3_s >= 0.0
            && rho_kg_m3.is_finite()
            && rho_kg_m3 > 0.0
            && mu_pa_s.is_finite()
            && mu_pa_s > 0.0
            && omega_rad_s.is_finite()
            && omega_rad_s >= 0.0)
        {
            return Err(ValvePortError::new("invalid gas/flow parameters"));
        }
        let a_eff = self.effective_area_m2(travel)?;
        let a_bore = self.bore_area_m2();
        if a_eff >= a_bore {
            return Ok(0.0);
        }
        let inv_diff = (1.0 / a_eff) - (1.0 / a_bore);
        let r_turb = rho_kg_m3 * inv_diff * inv_diff * u_rms_m3_s;
        let r_eff = det::sqrt(a_eff / PI);
        let r_poiseuille = 8.0 * PI * mu_pa_s * self.wall_thickness_m / (a_eff * a_eff);
        let r_visc = if omega_rad_s > 0.0 {
            let surf_r = det::sqrt(0.5 * rho_kg_m3 * mu_pa_s * omega_rad_s);
            let perim = TAU * r_eff;
            let r_bl = surf_r * perim * self.wall_thickness_m / (a_eff * a_eff);
            r_poiseuille.max(r_bl)
        } else {
            r_poiseuille
        };
        Ok(r_turb + r_visc)
    }

    /// Generate a strictly energy-bounded damped-oscillator felt-stop force impulse [N]
    /// when the piston impacts its travel stop at speed `impact_speed_m_s >= 0`.
    /// Returns `(force_samples_n, absorbed_energy_j)` with `absorbed_energy_j <= 0.5 m v^2`.
    pub fn felt_stop_impulse(
        &self,
        impact_speed_m_s: f64,
        sample_rate_hz: u32,
        duration_s: f64,
    ) -> Result<(Vec<f64>, f64), ValvePortError> {
        self.validate()?;
        if !(impact_speed_m_s.is_finite() && impact_speed_m_s >= 0.0) {
            return Err(ValvePortError::new("impact_speed_m_s must be finite non-negative"));
        }
        if sample_rate_hz == 0
            || sample_rate_hz > 384_000
            || !(duration_s.is_finite() && duration_s > 0.0 && duration_s <= 0.2)
        {
            return Err(ValvePortError::new("invalid sample_rate_hz or duration_s"));
        }
        let n = ((duration_s * f64::from(sample_rate_hz)).ceil() as usize).max(1);
        let dt = 1.0 / f64::from(sample_rate_hz);
        let mut forces = vec![0.0_f64; n];
        if impact_speed_m_s == 0.0 {
            return Ok((forces, 0.0));
        }
        let m = self.moving_mass_kg;
        let k = self.felt_stiffness_n_m;
        let c = 2.0 * self.felt_damping_ratio * det::sqrt(k * m);
        // Sub-stepped semi-implicit contact integration with unilateral lift-off (f >= 0).
        let sub = 8_usize;
        let h = dt / (sub as f64);
        let (mut x, mut v) = (0.0_f64, impact_speed_m_s);
        let mut work_j = 0.0;
        for slot in &mut forces {
            let mut f_sum = 0.0;
            for _ in 0..sub {
                if x > 0.0 || v > 0.0 {
                    let f = (k * x + c * v).max(0.0);
                    let a = -f / m;
                    let v_next = v + a * h;
                    let x_next = x + 0.5 * (v + v_next) * h;
                    if x_next <= 0.0 && v_next < 0.0 {
                        x = 0.0;
                        v = 0.0;
                    } else {
                        if f > 0.0 {
                            let v_mid = 0.5 * (v + v_next);
                            work_j += c * v_mid * v_mid * h;
                        }
                        x = x_next;
                        v = v_next;
                    }
                    f_sum += f;
                }
            }
            *slot = f_sum / (sub as f64);
        }
        let ke_in = 0.5 * m * impact_speed_m_s * impact_speed_m_s;
        Ok((forces, work_j.min(ke_in)))
    }
}

/// Deterministic stateful port turbulence generator for one moving brass valve.
#[derive(Debug, Clone)]
pub struct ValvePortNoise {
    spec: ValvePortSpec,
    state: u64,
    lp: f64,
    hp: f64,
    prev_in: f64,
}

impl ValvePortNoise {
    pub fn new(spec: ValvePortSpec, seed: u64) -> Result<Self, ValvePortError> {
        spec.validate()?;
        Ok(Self {
            spec,
            state: seed ^ 0xD6E8_FEB8_6659_FD93,
            lp: 0.0,
            hp: 0.0,
            prev_in: 0.0,
        })
    }

    fn next_normal(&mut self) -> f64 {
        let mut next = || {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
        };
        let u1 = (1.0 - next()).max(1e-15);
        let u2 = next();
        det::sqrt(-2.0 * det::ln(u1)) * det::cos(TAU * u2)
    }

    /// Advance one sample of port constriction turbulence pressure [Pa].
    /// Strictly `0.0` at resting stops `travel == 0.0` or `travel == 1.0`.
    pub fn step(
        &mut self,
        travel: f64,
        flow_m3_s: f64,
        rho_kg_m3: f64,
        dt_s: f64,
    ) -> Result<f64, ValvePortError> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ValvePortError::new("dt_s must be positive finite"));
        }
        let dp = self.spec.pressure_drop_pa(travel, flow_m3_s, rho_kg_m3)?;
        if dp == 0.0 || self.spec.noise_fraction == 0.0 {
            self.lp = 0.0;
            self.hp = 0.0;
            self.prev_in = 0.0;
            return Ok(0.0);
        }
        let a_eff = self.spec.effective_area_m2(travel)?;
        let d_eff = 2.0 * det::sqrt(a_eff / PI);
        let u_jet = flow_m3_s.abs() / a_eff;
        // Strouhal characteristic frequency f_c ~= 0.25 * u_jet / d_eff (bounded inside Nyquist).
        let nyq = 0.45 / dt_s;
        let f_lo = 350.0_f64.min(nyq);
        let fc = (0.25 * u_jet / d_eff).clamp(f_lo, nyq);
        let alpha_lp = 1.0 - det::exp(-TAU * fc * dt_s);
        let alpha_hp = det::exp(-TAU * (fc * 0.22).min(nyq) * dt_s);
        let w = self.next_normal();
        let hp_next = alpha_hp * (self.hp + w - self.prev_in);
        self.prev_in = w;
        self.hp = hp_next;
        self.lp += alpha_lp * (hp_next - self.lp);
        Ok(self.spec.noise_fraction * dp.abs() * self.lp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_lens_overlap_matches_analytic_oracles() {
        let r = 0.006;
        let full = PI * r * r;
        assert!((circular_lens_overlap_area(r, 0.0) - full).abs() <= 1e-18);
        assert_eq!(circular_lens_overlap_area(r, 2.0 * r), 0.0);
        assert_eq!(circular_lens_overlap_area(r, 3.0 * r), 0.0);
        // At d = r, area = r^2 * (2*pi/3 - sqrt(3)/2).
        let exact = r * r * (2.0 * PI / 3.0 - 0.5 * det::sqrt(3.0));
        assert!((circular_lens_overlap_area(r, r) - exact).abs() <= 1e-18);
    }

    #[test]
    fn resting_stops_have_zero_loss_zero_inertance_and_zero_noise() {
        let spec = ValvePortSpec::trumpet_ml_piston();
        let mut noise = ValvePortNoise::new(spec, 17).unwrap();
        for u in [0.0, 1.0] {
            assert_eq!(spec.pressure_drop_pa(u, 4e-4, 1.2).unwrap(), 0.0);
            assert_eq!(spec.excess_inertance(u, 1.2).unwrap(), 0.0);
            assert_eq!(spec.series_resistance(u, 4e-4, 1.2, 1.81e-5, 2000.0).unwrap(), 0.0);
            assert_eq!(noise.step(u, 4e-4, 1.2, 1.0 / 48_000.0).unwrap(), 0.0);
        }
    }

    #[test]
    fn mid_travel_is_strictly_passive_and_maximizes_throttling() {
        let spec = ValvePortSpec::trumpet_ml_piston();
        let rho = 1.204;
        for step in 0..=20 {
            let u = (step as f64) / 20.0;
            for flow in [-5e-4, -1e-4, 0.0, 1e-4, 5e-4] {
                let dp = spec.pressure_drop_pa(u, flow, rho).unwrap();
                assert!(flow * dp >= 0.0, "passivity violated at u={u}, flow={flow}, dp={dp}");
            }
        }
        let dp_mid = spec.pressure_drop_pa(0.5, 4e-4, rho).unwrap();
        let dp_quarter = spec.pressure_drop_pa(0.25, 4e-4, rho).unwrap();
        assert!(dp_mid > dp_quarter && dp_mid > 10.0, "dp_mid={dp_mid}, dp_quarter={dp_quarter}");
        let r_mid = spec.series_resistance(0.5, 4e-4, rho, 1.81e-5, TAU * 1500.0).unwrap();
        assert!(r_mid > 1e5, "expected substantial half-valve Q damping resistance, got {r_mid}");

        // Deterministic noise at mid-travel.
        let mut n1 = ValvePortNoise::new(spec, 99).unwrap();
        let mut n2 = ValvePortNoise::new(spec, 99).unwrap();
        let mut energy = 0.0;
        for _ in 0..256 {
            let a = n1.step(0.5, 4e-4, rho, 1.0 / 48_000.0).unwrap();
            let b = n2.step(0.5, 4e-4, rho, 1.0 / 48_000.0).unwrap();
            assert_eq!(a, b);
            energy += a * a;
        }
        assert!(energy > 0.0);
    }

    #[test]
    fn felt_stop_impulse_is_unilateral_and_energy_bounded() {
        let spec = ValvePortSpec::trumpet_ml_piston();
        let v0 = 0.6;
        let ke = 0.5 * spec.moving_mass_kg * v0 * v0;
        let (forces, absorbed) = spec.felt_stop_impulse(v0, 48_000, 0.03).unwrap();
        assert!(forces.iter().all(|&f| f.is_finite() && f >= 0.0));
        assert!(forces.iter().copied().fold(0.0, f64::max) > 1.0);
        assert!(absorbed > 0.0 && absorbed <= ke + 1e-15, "absorbed={absorbed}, ke={ke}");
        // Tails to zero after release.
        assert_eq!(*forces.last().unwrap(), 0.0);
    }

    #[test]
    fn fail_closed_refusals() {
        let spec = ValvePortSpec::trumpet_ml_piston();
        assert!(spec.overlap_areas_m2(-0.01).is_err());
        assert!(spec.overlap_areas_m2(1.01).is_err());
        assert!(spec.pressure_drop_pa(0.5, f64::NAN, 1.2).is_err());
        let mut bad = spec;
        bad.stroke_m = bad.bore_radius_m; // < 2*r
        assert!(bad.validate().is_err());

        // Invalid dt_s & low sample rates must never panic.
        let mut noise = ValvePortNoise::new(spec, 5).unwrap();
        assert!(noise.step(0.5, 4e-4, 1.2, 0.0).is_err());
        assert!(noise.step(0.5, 4e-4, 1.2, -1e-3).is_err());
        assert!(noise.step(0.5, 4e-4, 1.2, f64::NAN).is_err());
        assert!(noise.step(0.5, 4e-4, 1.2, 1.0 / 500.0).unwrap().is_finite());

        // Huge sample rate OOM guard in felt_stop_impulse.
        assert!(spec.felt_stop_impulse(0.5, 1_000_000, 0.02).is_err());

        // Continuous Poiseuille floor: low omega > 0 must not drop below omega == 0.
        let r_dc = spec.series_resistance(0.5, 0.0, 1.2, 1.81e-5, 0.0).unwrap();
        let r_low = spec.series_resistance(0.5, 0.0, 1.2, 1.81e-5, 1e-3).unwrap();
        assert!(r_low >= r_dc, "r_low={r_low} < r_dc={r_dc}");
    }
}
