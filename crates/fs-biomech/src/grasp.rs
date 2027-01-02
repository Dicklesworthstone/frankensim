//! Four compliant fingers hold a rigid handle about an opposed support.
//! A scraper against a board, a paint roller against a wall and a probe
//! against a specimen all balance the same normal forces and moments.
use crate::press::{Mechanics, Motion, Surface, Touch};

/// Finger systems and signed moment arms in metres from the support.
/// Supply at least one arm on each side for bidirectional control.
#[derive(Clone)]
pub struct Handle(pub [(Mechanics, f64); 4]);

pub struct Bearing {
    pub pads: [Touch; 4],
    pub moment_nm: f64,
}

impl Handle {
    /// Least-norm additional compression in N on the active side of the
    /// fulcrum. The four preload forces stay on even during a lift. The
    /// positive moment approaches the player's recruitment limit smoothly.
    pub fn recruit(&self, moment_nm: f64, preload_n: [f64; 4], limit_nm: f64) -> [f64; 4] {
        let arms = self.0.map(|(_, arm)| arm);
        let bias = (0..4).map(|i| arms[i] * preload_n[i]).sum::<f64>();
        let net = moment_nm - bias;
        let demand = net / (1. + (net.max(0.) / limit_nm).powi(6)).powf(1. / 6.);
        let active = arms.map(|arm| if net < 0. { arm.min(0.) } else { arm.max(0.) });
        let norm = active.iter().map(|x| x * x).sum::<f64>();
        if norm == 0. {
            return preload_n;
        }
        std::array::from_fn(|i| preload_n[i] + demand * active[i] / norm)
    }

    /// One millisecond of motion. Only the four normal reactions on the
    /// handle contribute to its moment. The goals are muscle inputs.
    pub fn advance(&self, hand: &mut [Motion; 4], goals_n: [f64; 4]) -> Bearing {
        let rigid = Surface {
            gap: 0.,
            action: 0.,
            tension: 0.,
            left: 1.,
            right: 1.,
        };
        let mut moment_nm = 0.;
        let pads = std::array::from_fn(|i| {
            let (system, arm) = self.0[i];
            let pad = hand[i].millisecond(system, rigid, goals_n[i]);
            moment_nm += pad.force * arm;
            pad
        });
        Bearing { pads, moment_nm }
    }
}

impl Bearing {
    /// Positive contact load in N at a resultant ahead of the support.
    /// A zero arm denotes flight. The object cannot pull on the surface.
    pub fn load(&self, weight_moment_nm: f64, arm_m: f64) -> f64 {
        if arm_m > 0. {
            (self.moment_nm + weight_moment_nm).max(0.) / arm_m
        } else {
            0.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::press::{Finger, HAND_MM};

    #[test]
    fn g1_scraper_warms_up_then_balances_about_the_thumb() {
        let finger = Finger::from_card(std::array::from_fn(|i| HAND_MM[0][i] * 0.001), None, false)
            .unwrap()
            .mechanics(0.046, 0.051)
            .unwrap();
        let handle = Handle([0.04, 0.02, -0.02, -0.04].map(|arm| (finger, arm)));
        // A 2 N cutting edge at 10 cm, a 1 N weight at 4 cm. With a
        // symmetric preload the first two digits must add 0.16 N m.
        let goals = handle.recruit(0.16, [0.5; 4], 8.);
        assert!((goals[0] - 3.7).abs() < 1e-9 && (goals[1] - 2.1).abs() < 1e-9);
        assert_eq!(&goals[2..], &[0.5; 2]);
        let mut hand = Default::default();
        let mut grip = handle.advance(&mut hand, goals);
        assert!(grip.load(0.04, 0.1) < 0.5);
        for _ in 1..450 {
            grip = handle.advance(&mut hand, goals);
        }
        assert!((grip.load(0.04, 0.1) - 2.).abs() < 1e-4);
        let thumb = grip.pads.iter().map(|pad| pad.force).sum::<f64>() + 1. - grip.load(0.04, 0.1);
        assert!((thumb - 5.8).abs() < 1e-4);
        assert_eq!(grip.load(0.04, 0.), 0.);
        // Change the balance until the blade rises.
        let reverse = handle.recruit(-0.08, [0.5; 4], 0.2);
        assert!(reverse[3] > reverse[2] && reverse[2] > reverse[1]);
        for _ in 0..450 {
            grip = handle.advance(&mut hand, reverse);
        }
        assert!((grip.moment_nm + 0.08).abs() < 1e-5);
        assert_eq!(grip.load(0.04, 0.1), 0.);
    }
}
