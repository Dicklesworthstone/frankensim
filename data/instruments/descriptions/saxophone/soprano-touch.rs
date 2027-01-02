// Nine contact points on the six main touches, two low-note spatulas
// and octave paddle. Digit lengths relative to the index, activation
// time (s) and spring preload (N) from the common touch player's
// Almeida et al. (2009) travel fit. No measured player motion here.
// One floating rocker divides the thumb stroke between the two vents.
// A common bar closes C♯ for either upper finger. Any lower stack finger
// closes F♯. The side and palm levers are separate gestures.
{
    use crate::keybank::{KeyBank, Link, Relay};
    use crate::respiratory::{Boundary, Grip};
    let plate = Link::default();
    let buttons = [
        (8, 1.00, 0.0198159, 0.0577133, plate),
        (11, 1.10, 0.0282349, 0.0524509, plate),
        (13, 1.03, 0.0319272, 0.0344553, plate),
        (16, 1.00, 0.0195229, 0.0595975, plate),
        (17, 1.10, 0.0149370, 0.0614706, plate),
        (18, 1.03, 0.0130308, 0.0533572, plate),
        (22, 0.80, 0.0185493, 0.0812241, plate),
        (20, 0.80, 0.0185493, 0.0812241, plate),
        (0, 0.92, 0.0146499, 0.1440494, Link { thumb: true, opens: true }),
    ];
    let relay = Relay { rocker: [0, 3, 13], bars: &[(7, &[8, 11]), (15, &[16, 17, 18])] };
    let bank = KeyBank::new(voice, buttons).link(relay, mass);
    // Clemente Table 2, medium trials of seven saxophonists. Fixed
    // upper incisor support and pressure under the blade, gram-force.
    // Adult MEP as for the opposed grip. Estimate the modal participation
    // at a lip 46% of the way along a cantilever from the clamp, and
    // the backing and travel of the jaw. The contacts are not in the score.
    let mut pump = Boundary::new(voice, Grip {
        mep_pa: 144.5 * 98.0665,
        seal_fraction: 10. / 18.,
        upper: 38.9 * 0.00980665,
        lower: 62.7 * 0.00980665,
        arm: 0.46 * 0.46 * (3. - 0.46) / 2.,
        backing: 0.0004,
        travel: 3.,
    })?;
    // Kaburagi's area functions already include the lateral pockets
    // under blowing pressure. Keep the yielding tract walls without
    // a second, expanding reservoir at the anterior cell.
    if !pump.ready(0.0018, None, Some(0.025)) { return None; }
    Some((bank, pump))
}
