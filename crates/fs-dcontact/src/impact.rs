//! A translating mass pressing a power-law contact against a moving surface.
//! The surface owner supplies its displacement and receives the opposite
//! force held over this step. Positive motion is toward the surface.

use crate::DContactError;

pub(super) fn compressed_force(k: f64, alpha: f64, penetration: f64) -> f64 {
    k * fs_math::det::pow(penetration, alpha)
}

/// Free mass and its unilateral elastic contact. The contact coefficient
/// already includes the physical measure of the contact patch.
#[derive(Clone, Copy, Debug)]
pub struct PowerImpactor {
    /// Mass in kg.
    pub mass_kg: f64,
    /// Initial signed velocity in m/s.
    pub speed_m_s: f64,
    /// Force coefficient in N/m^α.
    pub k_n_per_m_alpha: f64,
    /// Dimensionless compression exponent, at least one.
    pub alpha: f64,
}

impl PowerImpactor {
    /// Compressive force in N at a finite signed overlap in m.
    #[must_use]
    pub fn force(&self, overlap: f64) -> f64 {
        if overlap > 0. {
            compressed_force(self.k_n_per_m_alpha, self.alpha, overlap)
        } else {
            0.
        }
    }

    /// Start from a signed position in the same frame as the surface.
    /// A position below the surface coordinate gives an initial clearance.
    ///
    /// # Errors
    /// Refuses invalid mass, stiffness, exponent, position or kinetic energy.
    pub fn launch(self, position_m: f64) -> Result<FreeImpact, DContactError> {
        let state = FreeImpact {
            body: self,
            position_m,
            velocity_m_s: self.speed_m_s,
        };
        if !(self.mass_kg > 0.
            && self.k_n_per_m_alpha.is_finite()
            && self.k_n_per_m_alpha > 0.
            && self.alpha.is_finite()
            && self.alpha >= 1.
            && position_m.is_finite()
            && state.kinetic_j().is_finite())
        {
            return Err(DContactError::Parameter {
                what: "invalid free impact",
            });
        }
        Ok(state)
    }
}

/// State at a step boundary. No restitution or contact duration is prescribed.
#[derive(Clone, Copy, Debug)]
pub struct FreeImpact {
    body: PowerImpactor,
    position_m: f64,
    velocity_m_s: f64,
}

impl FreeImpact {
    /// Signed position in m and velocity in m/s.
    #[must_use]
    pub fn motion(self) -> (f64, f64) {
        (self.position_m, self.velocity_m_s)
    }

    /// Translational energy in J.
    #[must_use]
    pub fn kinetic_j(self) -> f64 {
        0.5 * self.body.mass_kg * self.velocity_m_s.powi(2)
    }

    /// Elastic energy in J at the sampled surface position in m.
    ///
    /// # Errors
    /// Refuses unrepresentable separation or storage.
    pub fn stored_j(self, surface_m: f64) -> Result<f64, DContactError> {
        let overlap = self.position_m - surface_m;
        let energy = self.body.force(overlap) * overlap.max(0.) / (self.body.alpha + 1.);
        if !overlap.is_finite() || !energy.is_finite() {
            return Err(DContactError::Parameter {
                what: "invalid free impact storage",
            });
        }
        Ok(energy)
    }

    /// Candidate kick then drift, and force in N exerted on the surface.
    /// Use the surface position at the start of the interval. Accept the
    /// returned state only after the receiving body accepts the same load.
    /// This explicit scheme has a timestep-dependent contact work defect.
    ///
    /// # Errors
    /// Refuses a nonpositive duration or unrepresentable motion or load.
    pub fn step(self, surface_m: f64, dt_s: f64) -> Result<(Self, f64), DContactError> {
        let overlap = self.position_m - surface_m;
        let force = self.body.force(overlap);
        let velocity_m_s = self.velocity_m_s - dt_s * force / self.body.mass_kg;
        let next = Self {
            position_m: self.position_m + dt_s * velocity_m_s,
            velocity_m_s,
            ..self
        };
        if !(dt_s > 0.
            && dt_s.is_finite()
            && overlap.is_finite()
            && force.is_finite()
            && next.position_m.is_finite()
            && next.kinetic_j().is_finite())
        {
            return Err(DContactError::Parameter {
                what: "invalid free impact step",
            });
        }
        Ok((next, force))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_g3_drop_weight_rebounds_from_a_translating_linear_stop() {
        let weight = PowerImpactor {
            mass_kg: 0.5,
            speed_m_s: 1.25,
            k_n_per_m_alpha: 200.,
            alpha: 1.,
        };
        let dt = 0.001;
        let omega = (weight.k_n_per_m_alpha / weight.mass_kg).sqrt();
        let mut fixed = weight.launch(0.).unwrap();
        let mut moving = PowerImpactor {
            speed_m_s: weight.speed_m_s + 0.75,
            ..weight
        }
        .launch(0.)
        .unwrap();
        let mut impulse = 0.;
        for i in 0..200 {
            let time = i as f64 * dt;
            let (next, f) = fixed.step(0., dt).unwrap();
            let (translated, g) = moving.step(0.75 * time, dt).unwrap();
            assert!((g - f).abs() < 1e-12);
            if omega * time < std::f64::consts::PI {
                let exact = weight.mass_kg * omega * weight.speed_m_s * (omega * time).sin();
                assert!((f - exact).abs() < 0.002);
                let storage = fixed.stored_j(0.).unwrap();
                assert!((storage - f * f / (2. * weight.k_n_per_m_alpha)).abs() < 1e-15);
            } else {
                assert_eq!(f, 0.);
            }
            impulse += f * dt;
            fixed = next;
            moving = translated;
        }
        let (x, v) = fixed.motion();
        assert!(x < 0. && (v + weight.speed_m_s).abs() < 1e-4);
        assert!((impulse - weight.mass_kg * (weight.speed_m_s - v)).abs() < 1e-14);
        assert!(fixed.step(f64::NAN, dt).is_err());
        assert!(fixed.step(0., -dt).is_err());
        assert!(fixed.stored_j(f64::INFINITY).is_err());
    }
}
