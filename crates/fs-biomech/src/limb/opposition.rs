//! The thumb and two fingers trap a transverse handle between them.
//! A camera slider, a pump or a sliding bolt can load either side of
//! the grasp. Travel of the handle relative to the palm compresses one
//! side and unloads the other. All three digits can lose contact.
use crate::press::{Finger, HAND_MM, Mechanics, Motion, Surface, Touch};

const DT: f64 = 0.00025;

/// Local finger geometry and commands fixed at the prepared grip.
pub struct Opposition {
    system: [Mechanics; 3],
    command: [[f64; 4]; 3],
    gap: f64,
    /// Activated tendons and relaxing tissue in thumb, index and middle.
    pub digits: [Motion; 3],
    /// Last compressions and normal loads in the same order.
    pub pads: [Touch; 3],
    /// Indentation relative to the handle [m]. A negative value is the
    /// clearance between an unloaded digit and the receding handle.
    pub depth: [f64; 3],
}

fn wall(gap: f64) -> Surface {
    Surface {
        gap,
        action: 0.,
        tension: 0.,
        left: 1.,
        right: 1.,
    }
}

impl Opposition {
    /// Seat a handle at rest before the arm starts moving. Supply the
    /// unloaded clearance and each knuckle-to-contact vector in the
    /// digit's flexion plane [m], and the steady squeeze on each side [N].
    /// The two fingers share the load equally at this posture. Supply
    /// the active force multiplier as in [Mechanics::muscle].
    pub fn seat(
        gap: f64,
        reach: [[f64; 2]; 3],
        squeeze: f64,
        gain: fn(f64) -> f64,
    ) -> Option<Self> {
        if !(gap > 0. && squeeze > 0. && (gap + squeeze).is_finite()) {
            return None;
        }
        let digit = |i: usize, [along, down]: [f64; 2]| {
            let card = std::array::from_fn(|j| HAND_MM[i][j] * 0.001);
            Finger::from_card(card, None, i == 4)?.mechanics(along, down)
        };
        let mut system = [
            digit(4, reach[0])?,
            digit(0, reach[1])?,
            digit(1, reach[2])?,
        ];
        for s in &mut system {
            s.muscle(gain);
        }
        let command = std::array::from_fn(|i| {
            system[i].command(wall(gap), if i == 0 { squeeze } else { 0.5 * squeeze })
        });
        let mut grip = Self {
            system,
            command,
            gap,
            digits: Default::default(),
            pads: Default::default(),
            depth: [0.; 3],
        };
        for _ in 0..1600 {
            grip.advance(0.)?;
        }
        Some(grip)
    }

    /// Step 250 µs. Separation is carriage minus palm along the guide
    /// [m], positive away from the thumb. Apply the return value [N]
    /// to the carriage and its negative to the hand. Refuse excursions
    /// beyond the unloaded clearance of this small-motion model.
    pub fn advance(&mut self, separation: f64) -> Option<f64> {
        if !separation.is_finite() || separation.abs() > self.gap {
            return None;
        }
        for i in 0..3 {
            let s = wall(self.gap + if i == 0 { separation } else { -separation });
            self.pads[i] = self.digits[i].step(self.system[i], s, self.command[i], DT);
            self.depth[i] = self.digits[i].y - s.gap;
        }
        let [a, b, c] = self.pads;
        let force = a.force - (b.force + c.force);
        force.is_finite().then_some(force)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Hold a small carriage on an inclined rail. The steady pad loads
    // must balance gravity and reverse when the rail is tipped back.
    #[test]
    fn g1_hold_against_either_slope() {
        let mut grip = Opposition::seat(
            0.008,
            [[0.052, 0.056], [0.046, 0.051], [0.05, 0.056]],
            6.,
            |_| 1.,
        )
        .unwrap();
        assert!(grip.advance(0.009).is_none());
        for (pad, target) in grip.pads.iter().zip([6., 3., 3.]) {
            assert!((pad.force - target).abs() < 0.02, "{pad:?}");
        }
        let (mut x, mut v) = (0., 0.);
        for load in [1., -1.] {
            for _ in 0..8000 {
                let force = grip.advance(x).unwrap();
                v += DT * (load + force - 1.2 * v) / 0.25;
                x += DT * v;
                assert!(grip.pads.iter().all(|p| p.force >= 0.));
            }
            assert!(load * x > 0.);
            assert!((load + grip.advance(x).unwrap()).abs() < 0.01);
        }
    }
}
