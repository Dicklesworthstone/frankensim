//! Load that soft tissue puts on a small body vibrating against it.
//!
//! A massage head, a bone-conduction transducer, a stethoscope bell and lips
//! on a vibrating blade all shake a patch of tissue only millimetres wide.
//! Near a kilohertz the tissue neither moves as a lump nor springs back. It
//! carries off shear waves, felt at the patch as added mass and resistance.

use core::f64::consts::PI;

/// Nearly incompressible Kelvin–Voigt solid. SI units.
#[derive(Clone, Copy, Debug)]
pub struct SoftMedium {
    /// kg/m³
    pub density: f64,
    /// Static shear modulus, Pa.
    pub shear: f64,
    /// Shear viscosity, Pa s.
    pub viscosity: f64,
}

/// Living skin of the forearm, Kelvin–Voigt fit of crawling shear waves at
/// 200 to 400 Hz. Saavedra et al., IEEE Access 10, 40571 (2022),
/// doi:10.1109/ACCESS.2022.3166514. A higher frequency extrapolates that
/// fit. The density of both sites is a round figure for soft tissue.
pub const FOREARM_SKIN: SoftMedium = SoftMedium {
    density: 1100.,
    shear: 6000.,
    viscosity: 5.5,
};

/// Skin of the thigh, from the same study.
pub const THIGH_SKIN: SoftMedium = SoftMedium {
    density: 1100.,
    shear: 3400.,
    viscosity: 3.2,
};

/// Force in phase with the velocity (N s/m) and with the acceleration (kg)
/// of a body in steady vibration. A mass below zero is a net spring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load {
    pub resistance: f64,
    pub mass: f64,
}

impl SoftMedium {
    /// A rigid sphere bonded inside the medium and shaken along a line at
    /// `omega` rad/s. Oestreicher, J. Acoust. Soc. Am. 23, 707 (1951),
    /// doi:10.1121/1.1906828, without compression waves.
    #[must_use]
    pub fn sphere(&self, radius: f64, omega: f64) -> Load {
        assert!(radius > 0. && omega > 0.);
        let displaced = 2. / 3. * PI * self.density * radius.powi(3);
        // Square of the complex shear length over the radius, (re, im).
        let scale = self.density * (omega * radius).powi(2);
        let (re, im) = (self.shear / scale, omega * self.viscosity / scale);
        let size = re.hypot(im);
        // Its root lies in the first quadrant: shear waves only leave.
        let (length, lag) = (((size + re) / 2.).sqrt(), ((size - re) / 2.).sqrt());
        Load {
            resistance: 9. * omega * displaced * (length + im),
            mass: displaced * (1. + 9. * (lag - re)),
        }
    }

    /// A patch pressed on the free surface shakes half of that space. Take
    /// the sphere whose equator has the area of the patch, in m².
    #[must_use]
    pub fn patch(&self, area: f64, omega: f64) -> Load {
        let whole = self.sphere((area / PI).sqrt(), omega);
        Load {
            resistance: whole.resistance / 2.,
            mass: whole.mass / 2.,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, relative: f64) {
        assert!((a / b - 1.).abs() < relative, "{a} {b}");
    }

    #[test]
    fn g1_slow_bead_in_honey_feels_stokes_drag() {
        let honey = SoftMedium {
            density: 1420.,
            shear: 0.,
            viscosity: 10.,
        };
        let a = 0.004;
        close(honey.sphere(a, 1e-4).resistance, 6. * PI * 10. * a, 1e-3);
    }

    /// Landau and Lifshitz, Fluid Mechanics, section 24, problem 5.
    #[test]
    fn g1_pendulum_bob_in_water_carries_its_boundary_layer() {
        let water = SoftMedium {
            density: 998.,
            shear: 0.,
            viscosity: 1.0e-3,
        };
        let (a, omega) = (0.01_f64, 6.);
        let layer = (2. * water.viscosity / (water.density * omega)).sqrt();
        let load = water.sphere(a, omega);
        let drag = 6. * PI * water.viscosity * a * (1. + a / layer);
        let mass = 2. / 3. * PI * water.density * a.powi(3) * (1. + 4.5 * layer / a);
        close(load.resistance, drag, 1e-12);
        close(load.mass, mass, 1e-12);
    }

    /// A bead pushed slowly in an incompressible gel springs back with
    /// 6 pi G a (Kelvin's solution, Poisson ratio one half).
    #[test]
    fn g1_bead_in_gel_springs_back() {
        let gel = SoftMedium {
            density: 1000.,
            shear: 800.,
            viscosity: 0.,
        };
        let (a, omega) = (5e-4, 0.1);
        let load = gel.sphere(a, omega);
        close(-load.mass * omega * omega, 6. * PI * 800. * a, 1e-3);
    }

    /// Passive tissue gives no energy back at any frequency.
    #[test]
    fn g0_tissue_only_takes_energy() {
        for i in 0..60 {
            let omega = 10_f64.powf(0.1 * f64::from(i));
            assert!(FOREARM_SKIN.patch(4e-5, omega).resistance > 0.);
        }
    }

    #[test]
    fn g3_wider_patch_moves_more_tissue() {
        let omega = 2. * PI * 2000.;
        let [small, wide] = [2e-5, 4e-5].map(|area| FOREARM_SKIN.patch(area, omega));
        assert!(wide.resistance > small.resistance && wide.mass > small.mass);
    }
}
