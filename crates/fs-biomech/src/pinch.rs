//! Soft oral contact on a moving load. A bite valve, a squeeze tube and
//! a tongue-operated assistive switch all return different displacements
//! under the same motor request. SI. No flow law or signal processing here.
use super::airway::{Joint, Lip};

const HINGE: f64 = 4.8;
const ATTACHMENT: f64 = 65.;
const TIP_STIFFNESS: f64 = 850.; // N/m

// Backward Euler with an implicit, one-sided stop. First solve for free
// motion. If it penetrates, include the stop in the *same* solve. The
// stop never pulls on release, even if the goal reverses within contact.
fn loaded(
    j: &mut Joint,
    dt: f64,
    goal: f64,
    mass: f64,
    spring: f64,
    end: f64,
    stiffness: f64,
) -> f64 {
    let a = mass + dt * (2. * (mass * spring).sqrt() + dt * spring);
    let v = (mass * j.v + dt * spring * (goal - j.x)) / a;
    let force = stiffness * (j.x + dt * v - end).max(0.) / (1. + dt * dt * stiffness / a);
    j.v = v - dt * force / a;
    j.x += dt * j.v;
    force
}

/// The upper incisors stay fixed. Positive jaw rotation closes the
/// mandible. The lower dental arch bears on the lower lip through the
/// same passive attachment stiffness as in the rigid rim reduction.
#[derive(Default)]
pub struct Pinch {
    pub upper: Lip,
    pub lower: Lip,
    pub jaw: Joint,
    pub tongue: Joint,
    pub teeth: [f64; 2],
    pub load: f64,
    pub clearance: f64,
    lever: f64,
    reach: f64,
    ready: f64,
    backing: f64,
    brace_pa: f64,
}

impl Pinch {
    /// Hinge to incisors, free tip clearance and resting overlap with
    /// the tissue supported by the teeth, in metres.
    pub fn new(lever: f64, reach: f64, backing: f64) -> Option<Self> {
        if !(0.07..=0.125).contains(&lever)
            || !(0.001..=0.012).contains(&reach)
            || !(0.0..=0.003).contains(&backing)
        {
            return None;
        }
        Some(Self {
            lever,
            reach,
            backing,
            clearance: reach,
            ..Self::default()
        })
    }

    /// Set the tongue's muscular target when not pressing, in metres
    /// behind the unloaded stop. The jaw and a moving load can still
    /// close this clearance. Changing posture does not teleport the tip.
    pub fn poise(&mut self, clearance_m: f64) -> bool {
        if !(0.0..=self.reach).contains(&clearance_m) {
            return false;
        }
        self.ready = self.reach - clearance_m;
        true
    }

    /// Inverse statics at fixed surfaces. Given a seated jaw angle (rad)
    /// and desired forces (N), return the free angle and active forces
    /// for `advance`. If support by the teeth alone exceeds the requested
    /// force, the muscle relaxes. No force is prescribed during motion.
    pub fn preload(&self, angle: f64, force: [f64; 2]) -> (f64, [f64; 2]) {
        let [upper, lower] = force;
        let top = ATTACHMENT * (self.backing - upper / Lip::K).max(0.);
        let bottom = ATTACHMENT * (self.backing + self.lever * angle - lower / Lip::K).max(0.);
        (
            angle + bottom * self.lever / HINGE,
            [(upper - top).max(0.), (lower - bottom).max(0.)],
        )
    }

    /// Additional normal force on each lip (N, positive inward) while
    /// bracing against a pressure measured inside the mouth. Estimate a
    /// linear pressure fall across the same labial strip as in the free
    /// slot. Muscle recruitment follows positive pressure, with a 25 ms
    /// time constant (assumed). The air load itself acts immediately.
    pub fn brace(&mut self, dt: f64, gauge_pa: f64) -> f64 {
        let load = 0.5 * Lip::AREA_M2 * (self.brace_pa - gauge_pa);
        self.brace_pa += dt / (0.025 + dt) * (gauge_pa.max(0.) - self.brace_pa);
        load
    }

    /// Compression of the anterior tongue against the stop, in metres.
    /// A command before contact has no effect on this displacement.
    pub fn indentation(&self) -> f64 {
        self.load / TIP_STIFFNESS
    }

    /// Supply the unloaded jaw angle (rad), active lip forces and
    /// intended tip load (N), and retreats of the three bearing surfaces
    /// from their unloaded positions (m). A positive retreat increases
    /// the distance the tissue must travel. Step at 4 kHz or faster.
    pub fn advance(
        &mut self,
        dt: f64,
        angle: f64,
        muscle: [f64; 2],
        touch: f64,
        retreat: [f64; 3],
    ) {
        // Same jaw and anterior blade inertia, stiffness and moving
        // floor fraction as OralSeal. Small angles about a playing grip.
        let r = self.lever;
        let end = (self.lower.inward - self.backing) / r;
        self.teeth[1] = loaded(
            &mut self.jaw,
            dt,
            angle,
            0.00048,
            HINGE,
            end,
            ATTACHMENT * r * r,
        ) / r;
        self.teeth[0] = ATTACHMENT * (self.backing - self.upper.inward).max(0.);
        self.upper
            .step(dt, muscle[0] + self.teeth[0], retreat[0], 0.002);
        self.lower
            .step(dt, muscle[1] + self.teeth[1], retreat[1], 0.0025);

        // Two springs in series at rest. A moving surface or an
        // interrupted stroke changes the delivered reaction.
        let goal = if touch > 0. {
            self.reach + touch * (1. / 540. + 1. / TIP_STIFFNESS)
        } else {
            self.ready
        };
        let edge = self.reach + retreat[2] - 0.28 * r * self.jaw.x;
        self.load = loaded(
            &mut self.tongue,
            dt,
            goal,
            0.0015,
            540.,
            edge,
            TIP_STIFFNESS,
        );
        self.clearance = (edge - self.tongue.x).max(0.);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_poised_switch_has_a_shorter_approach_but_the_same_static_force() {
        let press = |clearance| {
            let mut p = Pinch::new(0.09, 0.005, 0.).unwrap();
            assert!(p.poise(clearance));
            assert!(!p.poise(f64::NAN) && !p.poise(0.006));
            assert_eq!(p.tongue.x, 0.);
            let dt = 1. / 48_000.;
            for _ in 0..3600 {
                p.advance(dt, 0., [0.; 2], 0., [0.; 3]);
            }
            assert!((p.clearance - clearance).abs() < 1e-11);
            let mut first = None;
            for i in 0..3600 {
                p.advance(dt, 0., [0.; 2], 0.3, [0.; 3]);
                if p.load > 0. {
                    first.get_or_insert(i);
                }
            }
            assert!((p.load - 0.3).abs() < 1e-10);
            first.unwrap()
        };
        assert!(press(0.001) < press(0.005));
    }

    #[test]
    fn g1_preload_and_yield_of_a_bite_valve() {
        let mut p = Pinch::new(0.095, 0.002, 0.0012).unwrap();
        let (free, effort) = p.preload(-0.001, [0.24, 0.36]);
        for _ in 0..1600 {
            p.advance(0.00025, free, effort, 0., [0.; 3]);
        }
        assert!(p.teeth[0] > 0. && p.teeth[1] > 0.);
        assert!((p.jaw.x + 0.001).abs() < 1e-10);
        assert!((p.upper.force - 0.24).abs() < 1e-9);
        assert!((p.lower.force - 0.36).abs() < 1e-9);
        p.advance(0.00025, free, effort, 0., [0., 0.0005, 0.]);
        assert!((p.lower.force - (0.36 - Lip::K * 0.0005)).abs() < 1e-9);
    }

    #[test]
    fn g1_labial_load_at_a_pressure_step() {
        let mut p = Pinch::new(0.095, 0.002, 0.0012).unwrap();
        // A pressure ramp from 2 kPa to atmosphere over 18 × 5 mm.
        // The initial opening force is 90 mN on either side.
        for i in 0..=1200 {
            let load = p.brace(1. / 48_000., 2000.);
            if i == 0 {
                assert!((load + 0.090).abs() < 1e-14);
            }
            if i == 1200 {
                assert!((load + 0.090 / std::f64::consts::E).abs() < 2e-5);
            }
        }
        assert!(p.brace(1. / 48_000., 0.) > 0.);
    }

    #[test]
    fn g1_assistive_switch_reaction_and_release() {
        let mut p = Pinch::new(0.095, 0.0055, 0.).unwrap();
        let mut surface = [0.; 3];
        for &x in &[0., 0.0004, 0.0015] {
            surface[2] = x;
            for _ in 0..800 {
                p.advance(0.00025, 0., [0.1, 0.2], 0.3, surface);
                assert!(p.load >= 0. && p.clearance >= 0. && p.load * p.clearance == 0.);
            }
            let expected = (0.3 - x / (1. / 540. + 1. / 850.)).max(0.);
            assert!((p.load - expected).abs() < 1e-9);
            assert!((p.indentation() - (p.tongue.x - p.reach - x).max(0.)).abs() < 1e-12);
            assert!((p.upper.force - 0.1).abs() < 1e-8);
            assert!((p.lower.force - 0.2).abs() < 1e-8);
        }
        for _ in 0..800 {
            p.advance(0.00025, 0., [0.; 2], 0., [0.; 3]);
        }
        assert_eq!(p.load, 0.);
        assert_eq!(p.indentation(), 0.);
        assert!((p.clearance - 0.0055).abs() < 1e-9);
    }

    #[test]
    fn g3_incisor_support_reacts_on_the_hinge() {
        let mut p = Pinch::new(0.095, 0.0055, 0.0008).unwrap();
        for _ in 0..1200 {
            p.advance(0.00025, 0., [0.1; 2], 0., [0.; 3]);
        }
        assert!(p.jaw.x < 0. && p.teeth[0] > p.teeth[1] && p.teeth[1] > 0.);
        assert!((p.jaw.x * 4.8 + p.teeth[1] * 0.095).abs() < 1e-10);
        assert!((p.lower.force - p.teeth[1] - 0.1).abs() < 1e-9);
    }
}
