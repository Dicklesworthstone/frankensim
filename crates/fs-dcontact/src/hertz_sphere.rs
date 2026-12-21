//! Hertz point contact of elastic half-spaces with locally spherical
//! relative curvature. This dependency-free coefficient is shared by the
//! distributed and finite-difference impact solvers. Neither body needs to
//! be rigid. The caller supplies the reduced modulus and effective radius.

/// Power of indentation in the compressive force law.
pub const EXPONENT: f64 = 1.5;

/// One isotropic half-space's contribution to 1/E* [1/Pa]. The caller
/// supplies the admitted Young's modulus [Pa] and Poisson ratio.
#[must_use]
pub fn compliance(young_pa: f64, poisson: f64) -> f64 {
    (1.0 - poisson * poisson) / young_pa
}

/// Elastic contact time [s] of two approaching masses with F = K δ^(3/2).
/// Use positive reduced mass [kg], K [N/m^(3/2)] and closing speed [m/s].
/// The elastic integral 2 ∫₀¹ du / sqrt(1 − u^(5/2)) is retained at the
/// original four-decimal truncation. This isolated collision is a reference
/// scale, independent of whether the contact patch is circular or elliptic.
#[must_use]
pub fn duration_s(reduced_mass_kg: f64, k: f64, speed_m_s: f64) -> f64 {
    let depth = (5.0 * reduced_mass_kg * speed_m_s * speed_m_s / (4.0 * k)).powf(0.4);
    2.9432 * depth / speed_m_s
}

/// Read the elastic collision as a half-cycle. Returns frequency [Hz] and
/// the equivalent Kelvin-Voigt retardation [s] for the supplied loss tangent.
/// This conversion does not assign material loss or prescribe restitution.
#[must_use]
pub fn loss_reference(duration_s: f64, loss_tangent: f64) -> (f64, f64) {
    let frequency = 0.5 / duration_s;
    (
        frequency,
        loss_tangent / (std::f64::consts::TAU * frequency),
    )
}

/// Force coefficient in N/m^(3/2) for E* in Pa and R* in m.
/// The solver's admission step checks representability before use.
#[must_use]
pub fn coefficient(reduced_modulus_pa: f64, effective_radius_m: f64) -> f64 {
    (4.0 / 3.0) * reduced_modulus_pa * effective_radius_m.sqrt()
}

/// Admit a compressive contact only if the reduced properties and their
/// force coefficient are positive and representable in SI units.
pub fn checked_coefficient(reduced_modulus_pa: f64, effective_radius_m: f64) -> Option<f64> {
    if !(reduced_modulus_pa > 0.0 && effective_radius_m > 0.0) {
        return None;
    }
    let k = coefficient(reduced_modulus_pa, effective_radius_m);
    (k.is_finite() && k > 0.0).then_some(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_g3_ball_on_anvil_time_matches_the_elastic_energy_integral() {
        let steel = compliance(210e9, 0.3);
        let k = coefficient(1. / (2. * steel), 0.01);
        let (m, v) = (0.032, 0.65);
        let duration = duration_s(m, k, v);
        let energy = 0.5 * m * v * v;
        let peak = (2.5 * energy / k).powf(1. / 2.5);
        // Integrate dt = dδ/v(δ) on loading, removing the turning-point
        // singularity by substituting δ = peak (1 − u²).
        let n = 1024;
        let mut loading = 0.;
        for i in 0..n {
            let u = (i as f64 + 0.5) / n as f64;
            let potential = k * (peak * (1. - u * u)).powf(2.5) / 2.5;
            loading += 2. * peak * u / (2. * (energy - potential) / m).sqrt() / n as f64;
        }
        assert!((duration / (2. * loading) - 1.).abs() < 4e-5);
        assert_eq!(duration_s(2. * m, 2. * k, v), duration);
        let (frequency, time) = loss_reference(duration, 0.02);
        assert_eq!(frequency, 0.5 / duration);
        assert!((time * std::f64::consts::TAU * frequency - 0.02).abs() < 1e-16);
    }

    #[test]
    fn spherical_indenter_load_matches_integrated_contact_pressure() {
        // G1. A pressure p0 sqrt(1 - r²/a²) over the circular patch has
        // resultant 2 pi a² p0/3. Check the load independently of velocity.
        let (modulus, radius, depth) = (83e9, 0.012_f64, 1e-6_f64);
        let patch = (radius * depth).sqrt();
        let peak = 2.0 * modulus * patch / (std::f64::consts::PI * radius);
        let load = std::f64::consts::TAU * patch * patch * peak / 3.0;
        let law = coefficient(modulus, radius) * depth.powf(EXPONENT);
        assert!((load / law - 1.0).abs() < 1e-14);
    }
}
