//! Mouth breathing through a series restriction. The load supplies the
//! *actual* expiratory flow. Inspiration is driven by pressure effort.
use crate::airway::{OralSeal, Thorax};

pub struct OpenBreath {
    lungs: Thorax,
    mouth: OralSeal,
    throat_m2: f64,
}

impl OpenBreath {
    /// Effective area of the fixed restriction after contraction, in m².
    pub fn new(lungs: Thorax, mouth: OralSeal, throat_m2: f64) -> Option<Self> {
        (throat_m2.is_finite() && throat_m2 > 0.).then_some(Self {
            lungs,
            mouth,
            throat_m2,
        })
    }

    /// Air above residual volume, in m³.
    pub fn volume_m3(&self) -> f64 {
        self.lungs.left + self.lungs.right
    }

    /// One ms of held mouth pressure (Pa), signed positive for blowing
    /// and negative for inspiratory effort. Return mean inspired flow
    /// (m³/s). The free mouth does not bear on a solid rim. Stop on error.
    pub fn advance_ms(&mut self, pressure_pa: f64, out_m3_s: f64) -> Result<f64, &'static str> {
        if !(-3000.0..=2500.0).contains(&pressure_pa)
            || !out_m3_s.is_finite()
            || out_m3_s < 0.
            || (pressure_pa <= 0. && out_m3_s > 0.)
        {
            return Err("invalid pressure or conflicting flows");
        }
        let mut sum = 0.;
        for _ in 0..4 {
            self.mouth.step(0.00025, pressure_pa, 0.);
            // Quadratic losses add. Express the series combination back
            // at the mouth's discharge coefficient for Thorax::inspiration.
            let mouth = self.mouth.intake_area(self.mouth.corners);
            let area = mouth * (self.throat_m2 / self.throat_m2.hypot(0.65 * mouth));
            // At the faster flow clock the available volume can limit
            // an inspiration even under constant muscle effort.
            for _ in 0..12 {
                if pressure_pa > self.lungs.limit() || self.volume_m3() < out_m3_s / 48000. {
                    return Err("insufficient expiratory reserve");
                }
                let incoming = self.lungs.inspiration(-pressure_pa, area);
                self.lungs
                    .advance(1. / 48000., out_m3_s, incoming, pressure_pa.max(0.), area);
                sum += incoming;
            }
        }
        if !self.volume_m3().is_finite() || self.volume_m3() < 0. {
            return Err("invalid respiratory volume");
        }
        Ok(sum / 48.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::airway::Chest;

    #[test]
    fn g1_respiratory_trainer_closes_pressure_and_volume() {
        let chest = Chest {
            capacity: 0.005,
            initial: 0.003,
            resting: 0.0014,
            compliance: 1e-6,
            left_fraction: 0.45,
            resistance: [300_000., 250_000.],
            diaphragm_fraction: 0.6,
            diaphragm_area: 0.03,
        };
        let mouth = OralSeal::new(0.095, 0.0055, 0.020, 0.012).unwrap();
        let throat = 1e-4;
        let mut user = OpenBreath::new(Thorax::new(chest).unwrap(), mouth, throat).unwrap();
        assert!(user.advance_ms(-500., 0.001).is_err());
        assert!(user.advance_ms(-3001., 0.).is_err());
        assert_eq!(user.volume_m3(), chest.initial);
        let mut volume = chest.initial;
        for _ in 0..500 {
            assert_eq!(user.advance_ms(400., 0.001).unwrap(), 0.);
            volume -= 1e-6;
        }
        let mut flow = 0.;
        for _ in 0..300 {
            flow = user.advance_ms(-850., 0.).unwrap();
            volume += flow * 0.001;
        }
        assert!((user.volume_m3() - volume).abs() < 1e-14);
        // Settled jaw. Check each loss separately against imposed effort.
        let [l, r] = chest.resistance;
        let loss = |a: f64| 0.5 * 1.204 * (flow / a).powi(2);
        let drop = flow * l * r / (l + r)
            + loss(0.65 * user.mouth.corners)
            + loss(0.68 * user.mouth.airway)
            + loss(throat);
        assert!((drop - 850.).abs() < 0.01);
        // A second long expiration must stop before exhausting the
        // reserve. A prescribed downstream demand cannot create air.
        assert!((0..5000).any(|_| user.advance_ms(400., 0.001).is_err()));
        assert!(user.volume_m3() > 0.);
    }
}
