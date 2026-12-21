//! Mouth breathing through a series restriction. The load supplies the
//! *actual* expiratory flow. Inspiration is driven by pressure effort.
use crate::airway::{Chest, OralSeal, Thorax};

/// A free mouth blowing through a slot, e.g. pursed-lip breathing,
/// blowing out a candle or cooling a spoonful of food.
pub struct FreeBreath {
    body: OpenBreath,
    contraction: f64,
    density: f64,
}

/// State at a 1 ms boundary, SI. Flow rates are averages over the last
/// millisecond. The pressures straddle the moving tongue constriction.
#[derive(Clone, Copy, Debug)]
pub struct OralMotion {
    pub upstream_pa: f64,
    pub outlet_pa: f64,
    pub gap_m: f64,
    pub blade_m: f64,
    pub contact_n: f64,
    pub jaw_rad: f64,
    pub intake_m3_s: f64,
    pub outflow_m3_s: f64,
    pub reserve_m3: f64,
    pub descent_m: f64,
    pub left_m3: f64,
    pub right_m3: f64,
    pub airway_m2: f64,
    pub corners_m2: f64,
    pub upper_inward_m: f64,
    pub lower_inward_m: f64,
}

impl FreeBreath {
    /// Chest fields in declaration order, oral dimensions as in
    /// OralSeal::new, effective throat area, slot contraction and
    /// density of the expired gas. SI throughout.
    pub fn new(card: [f64; 16]) -> Option<Self> {
        let [
            capacity,
            initial,
            resting,
            compliance,
            left_fraction,
            rl,
            rr,
            diaphragm_fraction,
            diaphragm_area,
            lever,
            gap,
            width,
            corner,
            throat,
            contraction,
            density,
        ] = card;
        if !(0.0 < contraction && contraction <= 1.0 && (0.1..=10.).contains(&density)) {
            return None;
        }
        let lungs = Thorax::new(Chest {
            capacity,
            initial,
            resting,
            compliance,
            left_fraction,
            resistance: [rl, rr],
            diaphragm_fraction,
            diaphragm_area,
        })?;
        let mouth = OralSeal::new(lever, gap, width, corner)?;
        Some(Self {
            body: OpenBreath::new(lungs, mouth, throat)?,
            contraction,
            density,
        })
    }

    /// Signed upstream oral pressure (Pa), blade activation, braced
    /// opening height and width (m). A negative effort opens the jaw.
    /// On expiration the supply cannot exceed the available reserve.
    /// Stop on error. The free-slot model ends at lip collision.
    pub fn advance_ms(
        &mut self,
        pressure_pa: f64,
        closure: f64,
        height_m: f64,
        width_m: f64,
    ) -> Result<OralMotion, &'static str> {
        if !(-3000.0..=2500.0).contains(&pressure_pa)
            || !(0.0..=1.0).contains(&closure)
            || !(0.0001..=0.012).contains(&height_m)
            || !(0.001..=0.035).contains(&width_m)
        {
            return Err("invalid pressure, blade activation or lip dimensions");
        }
        let mut intake = 0.;
        let mut outflow = 0.;
        let mut head = 0.;
        let mut pressure = 0.;
        let mut gap = 0.;
        for _ in 0..4 {
            head = pressure_pa.min(self.body.lungs.limit());
            (pressure, gap) =
                self.body
                    .mouth
                    .free_step(head, closure, height_m, width_m, self.contraction);
            if gap <= 0. {
                return Err("free lips in contact");
            }
            let full = head;
            let outlet = pressure;
            let area = self.body.intake_area();
            for _ in 0..12 {
                // A held blow can lose support inside a tissue step.
                // At fixed openings the two losses keep their ratio.
                head = full.min(self.body.lungs.limit());
                if full > 0. {
                    pressure = outlet * (head / full);
                }
                let out = self.contraction * width_m * gap * (2. * pressure / self.density).sqrt();
                intake += self.body.transfer(head, out, area)?;
                outflow += out;
            }
        }
        Ok(OralMotion {
            upstream_pa: head,
            outlet_pa: pressure,
            gap_m: gap,
            blade_m: self.body.mouth.tongue.x,
            contact_n: self.body.mouth.contact,
            jaw_rad: self.body.mouth.jaw.x,
            intake_m3_s: intake / 48.,
            outflow_m3_s: outflow / 48.,
            reserve_m3: self.body.volume_m3(),
            descent_m: self.body.lungs.descent(),
            left_m3: self.body.lungs.left,
            right_m3: self.body.lungs.right,
            airway_m2: self.body.mouth.airway,
            corners_m2: self.body.mouth.corners,
            upper_inward_m: self.body.mouth.upper.inward,
            lower_inward_m: self.body.mouth.lower.inward,
        })
    }
}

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
            let area = self.intake_area();
            for _ in 0..12 {
                if pressure_pa > self.lungs.limit() {
                    return Err("insufficient expiratory reserve");
                }
                sum += self.transfer(pressure_pa, out_m3_s, area)?;
            }
        }
        Ok(sum / 48.)
    }

    fn intake_area(&self) -> f64 {
        // Quadratic losses add. Express the series combination back
        // at the mouth's discharge coefficient for Thorax::inspiration.
        let mouth = self.mouth.intake_area(self.mouth.corners);
        mouth * (self.throat_m2 / self.throat_m2.hypot(0.65 * mouth))
    }

    fn transfer(
        &mut self,
        pressure_pa: f64,
        out_m3_s: f64,
        area: f64,
    ) -> Result<f64, &'static str> {
        // At the faster flow clock the available volume can limit
        // an inspiration even under constant muscle effort.
        if self.volume_m3() < out_m3_s / 48000. {
            return Err("insufficient expiratory reserve");
        }
        let incoming = self.lungs.inspiration(-pressure_pa, area);
        self.lungs
            .advance(1. / 48000., out_m3_s, incoming, pressure_pa.max(0.), area);
        if !self.volume_m3().is_finite() || self.volume_m3() < 0. {
            return Err("invalid respiratory volume");
        }
        Ok(incoming)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn g1_pursed_lip_exhalation_and_refill() {
        let card = [
            0.005, 0.004, 0.0014, 1e-6, 0.45, 300000., 250000., 0.6, 0.03, 0.095, 0.0055, 0.02,
            0.012, 0.00014, 0.8, 1.18,
        ];
        let mut body = FreeBreath::new(card).unwrap();
        let mut reserve = card[1];
        assert!(body.advance_ms(900., 1.01, 0.001, 0.008).is_err());
        assert!(body.advance_ms(900., 0., 0.001, f64::NAN).is_err());
        for i in 0..650 {
            let p = if i < 470 { 900. } else { -550. };
            let u = body
                .advance_ms(p, f64::from((140..220).contains(&i)), 0.001, 0.008)
                .unwrap();
            assert_eq!(u.intake_m3_s * u.outflow_m3_s, 0.);
            reserve += 0.001 * (u.intake_m3_s - u.outflow_m3_s);
            assert!((u.reserve_m3 - reserve).abs() < 1e-14);
            assert_eq!(u.left_m3 + u.right_m3, u.reserve_m3);
            assert!((u.gap_m + u.upper_inward_m + u.lower_inward_m - 0.001).abs() < 1e-14);
            if i == 130 || i == 450 {
                let loss = |a: f64| 0.5 * card[15] * (u.outflow_m3_s / a).powi(2);
                let drops =
                    loss(0.68 * 0.020 * (0.0055 - u.blade_m)) + loss(card[14] * u.gap_m * 0.008);
                assert!((drops - p).abs() < 1e-6, "{i} ms, {drops} Pa, {u:?}");
            }
            if i == 210 {
                assert!(u.contact_n > 0. && u.gap_m < 0.001 && u.outflow_m3_s == 0.);
                assert_eq!((u.airway_m2, u.corners_m2), (0., 0.));
            }
            if i == 600 {
                assert!(u.jaw_rad > 0. && u.intake_m3_s > 0. && u.contact_n == 0.);
                assert!(u.airway_m2 > 0. && u.corners_m2 > 0.);
            }
        }
    }

    #[test]
    fn g3_free_blow_runs_out_and_can_resume() {
        let mut body = FreeBreath::new([
            0.005, 0.00035, 0.0014, 1e-6, 0.45, 300000., 250000., 0.6, 0.03, 0.095, 0.0055, 0.02,
            0.012, 0.00014, 0.8, 1.18,
        ])
        .unwrap();
        let mut reserve = 0.00035;
        for i in 0..2350 {
            let effort = if (1900..2300).contains(&i) {
                -650.
            } else {
                1100.
            };
            let u = body.advance_ms(effort, 0., 0.0014, 0.010).unwrap();
            reserve += 0.001 * (u.intake_m3_s - u.outflow_m3_s);
            assert!(reserve >= 0. && (u.reserve_m3 - reserve).abs() < 1e-14);
            if i == 1899 {
                assert!(u.outlet_pa < 1. && u.outflow_m3_s < 1e-5);
            }
            if i == 0 || i == 2349 {
                assert!(u.outlet_pa > 1000.);
            }
        }
    }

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
