//! Key and shank dimensions shared by the score and live assemblies.
//! Fields use SI. Posture and skin properties belong to fs-biomech.
use fs_biomech::normal_press::{Lever, Limb, Mechanism, Stop};
use fs_mbd::articulated::tendon::eval_pull_only_damped_cable;

pub const ESCAPE: f64 = 0.0088;
pub const RATIO: f64 = (0.047 - 0.002) / ESCAPE;
pub const WHITE_DIP: f64 = 0.010;
// Askenfelt & Jansson, Timing in the Action. In a grand the roller
// can re-engage after the key front has risen about a third of its dip.
pub const REPEAT: f64 = WHITE_DIP * 2. / 3.;
// Fletcher & Rossing §12.2 fig. 12.8. Key referred to the touch
// point, plus the parts of the action other than the hammer.
pub const KEY: f64 = 1.7e-3 / (0.226 * 0.226) + 0.0166;
pub const LIFT: f64 = 0.0045;
pub const PEDAL_DIP: f64 = 0.018;

/// Front pin stations match the two rows in the action drawing. The
/// back rail cloth is estimated 180 mm behind the common balance rail.
pub fn stop_arms(midi: u8) -> [f64; 2] {
    let front = if matches!(midi % 12, 1 | 3 | 6 | 8 | 10) { 0.064 } else { 0.022 };
    [(0.246 - front) / 0.226, (0.426 - 0.246) / 0.226]
}

/// The same reference posture, from close hand to full reach. A
/// solved pose from the score takes precedence over this estimate.
pub fn posture(digit: usize, lateral_m: f64) -> [f64; 3] {
    let spread = (lateral_m.abs() / 0.119).min(1.);
    if digit == 1 {
        [-0.02, 0.35, 0.62]
    } else {
        [0.09 - 0.19 * spread, 0.79 - 0.18 * spread, 1.29 - 0.28 * spread]
    }
}

/// Player intent. The restrained touch starts on the key. At a faster
/// contraction the fingertip also arrives with downward momentum.
pub fn approach(speed: f64) -> f64 {
    0.62 * (speed - 0.22).max(0.)
}

/// The rigid-mode mass in crown translation. See link_geometry and
/// flexure_link::Prepared. The nominal launch has zero bend speed.
pub fn reflected_head(head: f64) -> f64 {
    let l = 0.086;
    head * (1. + (0.040_f64 / l).powi(2)) + 560. * (32.38e-6 * l / 3. + 83.44e-12 / l)
}

/// Place an incoming finger on the moving lever. The resting roller is
/// picked up inelastically. Generalized momentum at the key front is
/// conserved and the kinetic energy cannot increase.
pub fn pickup(m: &Mechanism, dip: f64, velocity: f64, arrival: f64) -> [f64; 4] {
    [m.lever.arm * dip, arrival, dip, velocity * KEY / m.lever.mass_kg]
}

pub fn cable(extension: f64, speed: f64, stiffness: f64, damping: f64) -> f64 {
    eval_pull_only_damped_cable(extension, speed, 0., stiffness, damping).tension
}

/// Front punching and back-rail cloth. Hirschkorn (2004), Dynamic Model
/// of a Piano Action Mechanism, §2.2.3, Tables A.2, A.3 and A.8, contacts
/// 2 (Pk4/Pg4, front) and 3 (Pk5/Pg5, rear). Fits to a different grand
/// action, used with our lever arms. D is a model estimate, not a
/// measured loss coefficient of this instrument.
/// https://uwspace.uwaterloo.ca/items/18deda35-0851-4ac5-86ba-5bbde8d25315
/// None retains the uniform linear estimate for comparison.
fn stops(key: Option<u8>) -> Option<(Stop, Stop)> {
    const RETURN_N: f64 = 0.365;
    if let Some(key) = key {
        let [front, back] = stop_arms(key);
        let upper = Stop::cubic([2.42e10, -1.11e7, 6540.], 2.502, back, RETURN_N)?;
        let lower = Stop::cubic([4.41e10, -1.02e7, 15700.], 1.219, front, 0.)?;
        Some((upper, lower))
    } else {
        Some((Stop::linear(148_000., 4., RETURN_N), Stop::linear(148_000., 4., 0.)))
    }
}

/// depth_m is the contact station measured from the white-key lip.
pub fn assemble(limb: Limb, depth_m: f64, hammer_kg: f64, key: Option<u8>) -> Option<Mechanism> {
    let (upper, lower) = stops(key)?;
    Some(Mechanism {
        limb,
        cable,
        lever: Lever {
            arm: (0.246 - depth_m) / 0.226,
            mass_kg: KEY + reflected_head(hammer_kg) * RATIO * RATIO,
            travel_m: WHITE_DIP,
            upper,
            lower,
            spring_n_m: 8.,
            resistance_n: 0.115,
            bearing_ns_m: 0.22,
        },
    })
}
