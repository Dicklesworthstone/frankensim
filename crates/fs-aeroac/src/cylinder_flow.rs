//! Harmonic fluid loads on a long circular cylinder in a quiescent,
//! unbounded Newtonian fluid. SI units and exp(i omega t) throughout.
//! For small-amplitude motion the exact transverse Stokes solution uses
//! 1 + 4 K1(z)/(z K0(z)), z = (1+i) a / delta (Stuart 1963, reproduced
//! in Dolfo, Vigué & Lhuillier, arXiv:2011.12000, eq. 60). Axial flow
//! contributes shear alone. Neglect end effects, compressibility,
//! convection, confinement and coupling to nearby obstacles.
//!
//! Use the causal branch representation in fs-couple's air_path::cylinder
//! for transient fluid memory. A harmonic resistance is appropriate only
//! in a narrow band. A cable in a flowmeter, a translating needle or a
//! helical spring can all supply the local radius and motion.

use std::f64::consts::PI;
use std::ops::{Add, Div, Mul, Sub};

/// Arithmetic for scaled modified Bessel functions on the complex ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Complex {
    pub(crate) re: f64,
    pub(crate) im: f64,
}

impl Complex {
    pub(crate) const fn new(re: f64, im: f64) -> Complex {
        Complex { re, im }
    }
    pub(crate) fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn scale(self, s: f64) -> Complex {
        Complex::new(self.re * s, self.im * s)
    }
    fn exp(self) -> Complex {
        let m = self.re.exp();
        Complex::new(m * self.im.cos(), m * self.im.sin())
    }
}

impl Add for Complex {
    type Output = Complex;
    fn add(self, o: Complex) -> Complex {
        Complex::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Complex {
    type Output = Complex;
    fn sub(self, o: Complex) -> Complex {
        Complex::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Complex {
    type Output = Complex;
    fn mul(self, o: Complex) -> Complex {
        Complex::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl Div for Complex {
    type Output = Complex;
    fn div(self, o: Complex) -> Complex {
        let d = o.re * o.re + o.im * o.im;
        Complex::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

/// exp(z) K0(z) and exp(z) K1(z) for Re z > 0.
pub(crate) fn scaled_bessel_k01(z: Complex) -> Result<(Complex, Complex), String> {
    if !(z.re.is_finite() && z.im.is_finite()) || z.re <= 0.0 {
        return Err(format!(
            "modified Bessel K needs a finite z with Re z > 0, got {z:?}"
        ));
    }
    let t_max = (1.0 + 46.0 / z.re).acosh();
    let h = 0.1 / z.abs().max(1.0).sqrt();
    let steps = (t_max / h).ceil();
    // On the physical ray this quadrature takes a few hundred steps.
    // Reject a nonrepresentable decay width before casting a count.
    if !(1.0..=4096.0).contains(&steps) {
        return Err("Unresolved modified Bessel integration interval".into());
    }
    let steps = steps as usize;
    let mut k0 = Complex::new(0.5, 0.0);
    let mut k1 = Complex::new(0.5, 0.0);
    for j in 1..=steps {
        let t = j as f64 * h;
        let e = (z.scale(-(t.cosh() - 1.0))).exp();
        k0 = k0 + e;
        k1 = k1 + e.scale(t.cosh());
    }
    Ok((k0.scale(h), k1.scale(h)))
}

/// Added-mass and damping coefficients of an oscillating cylinder, and the
/// per-unit-length quantities they give in the declared fluid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylinderDrag {
    /// Cylinder radius a [m].
    pub radius_m: f64,
    /// Viscous penetration depth delta = sqrt(2 nu / omega) [m].
    pub penetration_depth_m: f64,
    /// Added-mass coefficient k (1 for inviscid potential flow).
    pub added_mass_coefficient: f64,
    /// Damping coefficient k'.
    pub damping_coefficient: f64,
    /// Added mass pi a^2 rho k [kg/m].
    pub added_mass_kg_per_m: f64,
    /// Drag resistance omega pi a^2 rho k' [N s/m^2]: force per unit length per unit speed.
    pub resistance_n_s_per_m2: f64,
}

impl CylinderDrag {
    /// a / delta.
    #[must_use]
    pub fn radius_over_penetration(&self) -> f64 {
        self.radius_m / self.penetration_depth_m
    }
}

/// Transverse resistance [N s/m²] in the thin boundary-layer limit.
/// Requires radius much larger than the penetration depth. This leading
/// term omits added mass and finite-radius corrections.
pub fn thin_layer(diameter_m: f64, omega_rad_s: f64, rho: f64, mu: f64) -> Option<f64> {
    if ![diameter_m, omega_rad_s, rho, mu]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
    {
        return None;
    }
    let r = PI * diameter_m * (2. * rho * mu * omega_rad_s).sqrt();
    (r > 0. && r.is_finite()).then_some(r)
}

fn medium(rho: f64, mu: f64) -> Result<(), String> {
    if rho > 0. && rho.is_finite() && mu > 0. && mu.is_finite() {
        Ok(())
    } else {
        Err("Expected positive finite density and dynamic viscosity".into())
    }
}

/// Added mass and transverse resistance. Supply radius [m], frequency
/// [rad/s], mass density [kg/m³] and dynamic viscosity [Pa s].
pub fn transverse(
    radius_m: f64,
    omega_rad_s: f64,
    rho: f64,
    mu: f64,
) -> Result<CylinderDrag, String> {
    medium(rho, mu)?;
    if !(radius_m.is_finite() && radius_m > 0.0 && omega_rad_s.is_finite() && omega_rad_s > 0.0) {
        return Err(format!(
            "oscillating-cylinder drag needs a positive radius and angular frequency, got a {radius_m} m, omega {omega_rad_s} rad/s"
        ));
    }
    let delta = (2.0 * mu / (rho * omega_rad_s)).sqrt();
    let r = radius_m / delta;
    let alpha = Complex::new(r, r);
    let (k0, k1) = scaled_bessel_k01(alpha)?;
    let h = Complex::new(1.0, 0.0) + Complex::new(4.0, 0.0) * k1 / (alpha * k0);
    let (k, k_prime) = (h.re, -h.im);
    let displaced = PI * radius_m * radius_m * rho;
    let result = CylinderDrag {
        radius_m,
        penetration_depth_m: delta,
        added_mass_coefficient: k,
        damping_coefficient: k_prime,
        added_mass_kg_per_m: displaced * k,
        resistance_n_s_per_m2: omega_rad_s * displaced * k_prime,
    };
    if [result.added_mass_kg_per_m, result.resistance_n_s_per_m2]
        .iter()
        .all(|v| v.is_finite() && *v > 0.)
    {
        Ok(result)
    } else {
        Err("Unrepresentable transverse fluid load".into())
    }
}

/// Resistance to axial translation [N s/m²], with the same arguments
/// and domain of validity as [`transverse`].
pub fn axial(radius_m: f64, omega_rad_s: f64, rho: f64, mu: f64) -> Result<f64, String> {
    medium(rho, mu)?;
    if !(radius_m.is_finite() && radius_m > 0.0 && omega_rad_s.is_finite() && omega_rad_s > 0.0) {
        return Err(format!(
            "sliding-cylinder drag needs a positive radius and angular frequency, got a {radius_m} m, omega {omega_rad_s} rad/s"
        ));
    }
    let r = radius_m / (2.0 * mu / (rho * omega_rad_s)).sqrt();
    let alpha = Complex::new(r, r);
    let (k0, k1) = scaled_bessel_k01(alpha)?;
    let resistance = 2.0 * PI * mu * (alpha * k1 / k0).re;
    if resistance.is_finite() && resistance > 0. {
        Ok(resistance)
    } else {
        Err("Unrepresentable axial fluid load".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_submerged_cylinder_reaches_the_flat_layer_limit() {
        let (a, rho, mu) = (0.01, 1000., 0.001);
        let mut previous = 1.;
        for ratio in [5., 10., 20., 40., 80., 160., 320.] {
            let omega = 2. * mu * ratio * ratio / (rho * a * a);
            let axis = axial(a, omega, rho, mu).unwrap();
            let cross = transverse(a, omega, rho, mu).unwrap();
            let limit = thin_layer(2. * a, omega, rho, mu).unwrap();
            let error = (cross.resistance_n_s_per_m2 / limit - 1.).abs();
            assert!((cross.resistance_n_s_per_m2 / axis - 2.).abs() < 1e-12);
            assert!(cross.added_mass_coefficient > 1. && error < 0.55 * previous);
            previous = error;
        }
        assert!(previous < 0.002);
        assert!(thin_layer(a, 100., rho, -mu).is_none());
        assert!(transverse(a, 100., f64::NAN, mu).is_err());
        assert!(transverse(f64::MIN_POSITIVE, 1., 1., 2.).is_err());
    }
}
