//! Hertz point contact of elastic half-spaces with locally spherical
//! relative curvature. This dependency-free coefficient is shared by the
//! distributed and finite-difference impact solvers. Neither body needs to
//! be rigid. The caller supplies the reduced modulus and effective radius.

/// Power of indentation in the compressive force law.
pub const EXPONENT: f64 = 1.5;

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
