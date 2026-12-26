//! Coupled flexion and unilateral contact on a spring-loaded slider.
use crate::pulp::Relaxing;

// Index study. Rows in order are link lengths (m), masses (kg), deep
// flexor and extensor arms (m), rest angles (rad) and the finger and
// opposed-thumb joint ratios. The numeric table is also a Rust array.
const INDEX: [[f64; 3]; 7] = include!("../../../data/anatomy/human/flexion.json");

// Relaxed and transient stiffness (N/m), cubic stiffness (N/m³) and
// relaxation time (s). The static support view uses this same pad.
const PAD: [f64; 4] = include!("../../../data/anatomy/human/flexion_pad.json");

/// Rotary lever operating a translating, preloaded slider through a
/// unilateral viscoelastic pad. Stops arrest velocity without rebound.
#[derive(Clone, Copy)]
pub struct PaddedLever {
    pub inertia_kg_m2: f64,
    pub jacobian_m_rad: f64,
    pub gap_m: f64,
    pub travel_m: f64,
    pub slider_kg: f64,
    pub preload_n: f64,
    pub spring_rise_fraction: f64,
    pub drag_n_s_m: f64,
    pub relaxation_s: f64,
    pub relaxed_n_m: f64,
    pub transient_n_m: f64,
    pub cubic_n_m3: f64,
}

#[derive(Clone, Copy, Default)]
pub struct LeverState {
    pub angle_rad: f64,
    pub speed_rad_s: f64,
    pub relaxation_m: f64,
    pub contact_n: f64,
    pub slider_m: f64,
    pub slider_m_s: f64,
}

impl PaddedLever {
    /// Symplectic Euler at the supplied mechanical time step. The caller
    /// must resolve both the contact time and the pad relaxation time.
    pub fn advance(&self, s: &mut LeverState, torque_nm: f64, dt_s: f64) {
        let depth = (self.jacobian_m_rad * s.angle_rad - self.gap_m - s.slider_m).max(0.);
        s.relaxation_m += dt_s * (depth - s.relaxation_m) / self.relaxation_s;
        // Preserve the explicit relaxation step of the coupled integrator.
        // No finite-depth stop or velocity stiffening on this pad.
        s.contact_n = Relaxing {
            relaxed: self.relaxed_n_m,
            transient: self.transient_n_m,
            cubic: self.cubic_n_m3,
            limit_m: f64::INFINITY,
            floor: 1.,
            relax_s: self.relaxation_s,
            rate_s_m: 0.,
        }
        .force(depth, s.relaxation_m, 0.);
        s.speed_rad_s +=
            dt_s * (torque_nm - self.jacobian_m_rad * s.contact_n) / self.inertia_kg_m2;
        s.angle_rad += dt_s * s.speed_rad_s;
        let restoring =
            self.preload_n * (1. + self.spring_rise_fraction * s.slider_m / self.travel_m);
        s.slider_m_s +=
            dt_s * (s.contact_n - restoring - self.drag_n_s_m * s.slider_m_s) / self.slider_kg;
        s.slider_m += dt_s * s.slider_m_s;
        if s.slider_m <= 0. || s.slider_m >= self.travel_m {
            s.slider_m = s.slider_m.clamp(0., self.travel_m);
            s.slider_m_s = 0.;
        }
    }
}

/// One tensile element. The signed moment arm sets both payout and torque
/// direction. A slack cable contributes no compressive force.
#[derive(Clone, Copy)]
pub struct Tendon {
    pub arm_m: f64,
    pub stiffness_n_m: f64,
    pub prestretch_m: f64,
    pub excursion_m: f64,
}

impl Tendon {
    pub fn tension_n(&self, angle_rad: f64, activation: f64) -> f64 {
        let stretch = self.prestretch_m + self.excursion_m * activation - self.arm_m * angle_rad;
        self.stiffness_n_m * stretch.max(0.)
    }

    pub fn torque_nm(&self, angle_rad: f64, activation: f64) -> f64 {
        self.arm_m * self.tension_n(angle_rad, activation)
    }
}

/// A three-joint grip with a *separately solved* contact reaction.
/// Use for an applicator on compliant skin, a hand brake or a socket
/// latch. Unlike the self-contained slider above, the contact can be a
/// field of pressures, carried back here as a resultant along the normal.
#[derive(Clone, Copy)]
pub struct Axis {
    coupling: [f64; 3],
    jacobian: f64,
    arm: f64,
    mass: f64,
    rise: f64,
}

include!("../../../data/anatomy/human/articulation.rs");

impl Axis {
    const fn new(span: f64, mass: f64, rise: f64, digit: usize) -> Self {
        let row = crate::press::HAND_MM[digit];
        let [a, b, c] = if digit == 4 {
            [0.32, 0.47, 0.38]
        } else {
            [0.36, 0.56, 0.36]
        };
        Self {
            coupling: [a, b, c],
            jacobian: span * (0.80 * a + 0.46 * b + 0.19 * c),
            // Project the digit's three flexor arms onto its curl axis.
            arm: 0.001 * (row[3] * a + row[4] * b + row[5] * c),
            mass,
            rise,
        }
    }
}

/// Small normal displacement in metres and speed in m/s. Positive
/// motion closes the grasp. Tendon rest lengths change over finite time.
pub struct FreeTip {
    pub x: f64,
    pub v: f64,
    command: f64,
    held: f64,
    closing: bool,
    start: f64,
    recruited: f64,
}

pub struct Pull {
    pub radians: [f64; 3],
    pub flexor_n: f64,
    pub extensor_n: f64,
}

impl FreeTip {
    pub fn at(x: f64) -> Self {
        Self {
            x,
            v: 0.,
            command: x,
            held: 0.,
            closing: false,
            start: 0.,
            recruited: 0.,
        }
    }

    /// Time since the last change of motor direction, up to the
    /// end of the phasic recruitment interval.
    pub fn elapsed(&self, dt: f64) -> f64 {
        (self.held + dt).min(0.060)
    }

    /// Input the relaxed and flexed motor targets in metres. The
    /// response is sampled before advancing, like the external load.
    /// Web and contact supply positive inward and outward forces in N.
    /// Use small steps resolving the finger and external contact (6 kHz
    /// for the layered patch). The caller supplies physical travel limits.
    pub fn step(
        &mut self,
        axis: Axis,
        dt: f64,
        closing: bool,
        [hover, target]: [f64; 2],
        [web, contact]: [f64; 2],
        [lo, hi]: [f64; 2],
    ) -> Pull {
        self.held = self.elapsed(dt);
        if closing != self.closing {
            self.start = self.recruited;
            self.held = 0.;
            self.closing = closing;
        }
        // Smooth the command, never the contact or the displacement.
        let u = (self.held / axis.rise).min(1.);
        let ramp = u * u * u * (10. + u * (-15. + 6. * u));
        self.recruited = self.start + (if closing { 1. } else { 0. } - self.start) * ramp;
        let drive = hover + self.recruited * (target - hover);
        self.command += dt / DELAY * (drive - self.command);

        let angle = self.x / axis.jacobian;
        let strain = axis.arm * (self.command / axis.jacobian - angle);
        let stiffness = REFLECTED * (axis.jacobian / axis.arm).powi(2);
        let flexor_n = (PRELOAD + stiffness * strain).clamp(0., MAX_PULL[0]);
        let extensor_n = (PRELOAD - stiffness * strain).clamp(0., MAX_PULL[1]);
        let torque = (flexor_n - extensor_n) * axis.arm - LIGAMENT * angle;
        let drag = 2. * DAMPING_RATIO * (axis.mass * REFLECTED).sqrt();
        let force = torque / axis.jacobian + web - drag * self.v - contact;
        self.v += dt * force / axis.mass;
        self.x += dt * self.v;
        if self.x < lo || self.x > hi {
            self.x = self.x.clamp(lo, hi);
            self.v = 0.;
        }
        Pull {
            radians: axis.coupling.map(|q| angle * q),
            flexor_n,
            extensor_n,
        }
    }
}

#[test]
fn g1_applicator_on_elastic_bedding() {
    // Both tendons taut. Inverse static balance against a spring of
    // known stiffness, then loss of contact and return on release.
    let axis = Axis::INDEX;
    let mut tip = FreeTip::at(0.);
    let press = 0.00012;
    let stiffness = 1200.;
    let expected =
        2. * REFLECTED * press / (2. * REFLECTED + stiffness + LIGAMENT / axis.jacobian.powi(2));
    for closing in [true, false] {
        for _ in 0..1800 {
            let load = stiffness * tip.x.max(0.);
            let pull = tip.step(
                axis,
                1. / 6000.,
                closing,
                [0., press],
                [0., load],
                [-0.01, 0.01],
            );
            assert!(pull.flexor_n > 0. && pull.extensor_n > 0.);
        }
        assert!((tip.x - if closing { expected } else { 0. }).abs() < 1e-10);
    }
}

/// One-coordinate reduction for motion constrained along a contact normal.
/// The passive spring and tendon properties are estimates for an adult.
#[derive(Clone, Copy)]
pub struct Press {
    // Normal displacement is J q for concerted flexion q (rad).
    pub lever: PaddedLever,
    pub state: LeverState,
    pub flexor: Tendon,
    pub extensor: Tendon,
    pub flex: f64,
    pub extend: f64,
    /// Flexion (rad) about which the opposed muscles balance at rest. One
    /// pays out as the other takes up, so a limb changes its pose without
    /// working against its own tendons. Zero is the pose of the card.
    pub posture_rad: f64,
}

impl Press {
    /// Positive length scale relative to the index. Supply the opposing
    /// object's spring preload, clearance, stroke and translating mass in SI.
    pub fn new(
        scale: f64,
        thumb: bool,
        preload_n: f64,
        gap_m: f64,
        travel_m: f64,
        slider_kg: f64,
    ) -> Self {
        // Linearise about a curved hand. Project the three hinges onto
        // one flexion synergy. The thumb has two moving links here.
        // Pollard & Gilbert, figs 8–9, index geometry and FDP/EDC arms.
        let [lengths, masses, deep, dorsal, pose, finger, opposed] = INDEX;
        let ratio = if thumb { opposed } else { finger };
        let mut jacobian = 0.;
        let mut inertia = 0.;
        let mut flexor = 0.;
        let mut extensor = 0.;
        let mut angle = 0.0_f64;
        let mut rate = 0.;
        let (mut x, mut y) = (0., 0.);
        for i in 0..if thumb { 2 } else { 3 } {
            let link = scale * lengths[i];
            let mass = scale.powi(3) * masses[i];
            angle += pose[i];
            rate += ratio[i];
            let dx = link * rate * angle.cos();
            let dy = link * rate * angle.sin();
            // Segment COM motion plus rotation about its own centroid.
            inertia += mass
                * ((x + dx / 2.).powi(2) + (y + dy / 2.).powi(2) + (link * rate).powi(2) / 12.);
            x += dx;
            y += dy;
            jacobian += dx;
            flexor += scale * ratio[i] * deep[i];
            extensor += scale * ratio[i] * dorsal[i];
        }
        let excursion = if thumb { 0.0039 } else { 0.0032 };
        let [relaxed_n_m, transient_n_m, cubic_n_m3, relaxation_s] = PAD;
        Self {
            lever: PaddedLever {
                inertia_kg_m2: inertia,
                jacobian_m_rad: jacobian,
                gap_m,
                travel_m,
                slider_kg,
                preload_n,
                spring_rise_fraction: 0.5,
                drag_n_s_m: 0.22,
                relaxation_s,
                relaxed_n_m,
                transient_n_m,
                cubic_n_m3,
            },
            state: LeverState::default(),
            flexor: Tendon {
                arm_m: flexor,
                stiffness_n_m: 24000.,
                prestretch_m: 0.0001,
                excursion_m: excursion,
            },
            extensor: Tendon {
                arm_m: -extensor,
                stiffness_n_m: 18000.,
                prestretch_m: 0.00018,
                excursion_m: 0.0035,
            },
            flex: 0.,
            extend: 0.,
            posture_rad: 0.,
        }
    }

    /// Hold the free tip this far (m) behind its approach to the object.
    pub fn withdraw(&mut self, clearance_m: f64) {
        self.posture_rad = -clearance_m / self.lever.jacobian_m_rad;
    }

    pub fn flexor_tension_n(&self) -> f64 {
        self.flexor
            .tension_n(self.state.angle_rad - self.posture_rad, self.flex)
    }

    /// Signed resistance to bending away from rest.
    pub fn ligament_nm(&self) -> f64 {
        let q = self.state.angle_rad;
        q * (0.12 + 15. * q * q)
    }

    /// Flexor activation that keeps the slider at rest at a fraction of its
    /// travel, with the extensor relaxed and the pad fully crept. This is
    /// the static balance only. A moving finger can miss the mark.
    pub fn hold(&self, fraction: f64) -> f64 {
        let k = &self.lever;
        let load = k.preload_n * (1. + k.spring_rise_fraction * fraction);
        let skin = Relaxing {
            relaxed: k.relaxed_n_m,
            transient: k.transient_n_m,
            cubic: k.cubic_n_m3,
            limit_m: f64::INFINITY,
            floor: 1.,
            relax_s: k.relaxation_s,
            rate_s_m: 0.,
        };
        let mut at = *self;
        at.state.angle_rad =
            (k.gap_m + fraction * k.travel_m + skin.relaxed_depth(load)) / k.jacobian_m_rad;
        let q = at.state.angle_rad - self.posture_rad;
        let torque = load * k.jacobian_m_rad + at.ligament_nm() - at.extensor.torque_nm(q, 0.);
        let f = &self.flexor;
        let stretch = torque / (f.arm_m * f.stiffness_n_m);
        ((stretch - f.prestretch_m + f.arm_m * q) / f.excursion_m).clamp(0., 1.)
    }

    /// One mechanical substep. Drives are normalized excitation, and the
    /// supplied activation law returns inverse seconds given drive and state.
    pub fn advance(&mut self, drive: [f64; 2], dt_s: f64, rate: impl Fn(f64, f64) -> f64) {
        self.flex += dt_s * rate(drive[0], self.flex);
        self.extend += dt_s * rate(drive[1], self.extend);
        let q = self.state.angle_rad - self.posture_rad;
        let torque = self.flexor.torque_nm(q, self.flex) + self.extensor.torque_nm(q, self.extend)
            - self.ligament_nm()
            - 4.5 * self.lever.jacobian_m_rad.powi(2) * self.state.speed_rad_s;
        self.lever.advance(&mut self.state, torque, dt_s);
    }
}

/// A sampled, rate-limited positioning command. Per-step change in speed
/// is specified explicitly to match a discrete actuator controller.
pub struct TravelLimits {
    pub lower_m: f64,
    pub upper_m: f64,
    pub speed_m_s: f64,
    pub speed_increment_m_s: f64,
}

impl TravelLimits {
    pub fn track(&self, position: &mut f64, speed: &mut f64, target_m: f64, rate_hz: f64) {
        let dv = self.speed_increment_m_s;
        let d = (target_m - *position) * rate_hz;
        // The remaining distance must accommodate v, v-dv, ... down to
        // rest. Invert that triangular sum at the controller's own rate.
        let braking_speed = |distance: f64| {
            let steps = ((0.25 + 2. * distance / dv).sqrt() + 0.5).floor().max(1.);
            distance / steps + 0.5 * (steps - 1.) * dv
        };
        let goal = if (d - *speed).abs() <= dv {
            d
        } else {
            braking_speed(d.abs()).copysign(d)
        };
        let limit = if goal > 0. {
            self.upper_m - *position
        } else {
            *position - self.lower_m
        };
        let safe = self.speed_m_s.min(braking_speed(rate_hz * limit.max(0.)));
        *speed = goal.clamp(-safe, safe).clamp(*speed - dv, *speed + dv);
        *position += *speed * rate_hz.recip();
    }
}

/// A moving pair of lips or jaws. Coordinates are reach, half gap,
/// half width and centreline displacement, in metres.
pub struct Opening {
    pub position: [f64; 4],
    pub velocity: [f64; 4],
}

impl Opening {
    pub fn track(&mut self, goal: [f64; 4], bounds: &[TravelLimits; 4], rate_hz: f64) {
        for i in 0..4 {
            bounds[i].track(
                &mut self.position[i],
                &mut self.velocity[i],
                goal[i],
                rate_hz,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_stationary_push_button_balances_finger_torque_and_spring() {
        // A held switch halfway to the end stop. Choose the depth first,
        // then the load required to maintain it, independent of the stepper.
        let mut switch = Press::new(1., false, 0., 0.0003, 0.003, 0.004).lever;
        let travel = 0.0015;
        let depth: f64 = 0.001;
        let load = 220. * depth + 1.2e8 * depth.powi(3);
        switch.preload_n = load / 1.25;
        let mut state = LeverState {
            angle_rad: (switch.gap_m + travel + depth) / switch.jacobian_m_rad,
            slider_m: travel,
            relaxation_m: depth,
            ..LeverState::default()
        };
        for _ in 0..400 {
            switch.advance(&mut state, load * switch.jacobian_m_rad, 0.00025);
        }
        assert!((state.contact_n - load).abs() < 1e-12);
        assert!((state.slider_m - travel).abs() < 1e-14);
    }

    #[test]
    fn g3_holding_activation_brings_a_dispenser_plunger_to_the_asked_depth() {
        // The depth is what the integrator settles at from rest. The static
        // inverse never sees it.
        for (scale, travel, fraction) in [(1., 0.004, 0.35), (0.9, 0.003, 0.8)] {
            let mut p = Press::new(scale, false, 1.5, 0.0004, travel, 0.012);
            let u = p.hold(fraction);
            assert!((0.05..0.95).contains(&u), "activation {u}");
            for _ in 0..12_000 {
                p.advance([u, 0.], 0.00025, |u, a| (u - a) / 0.012);
            }
            let reached = p.state.slider_m / travel;
            assert!((reached - fraction).abs() < 1e-6, "{reached}");
            // Twice the spring needs more, and half the depth less.
            assert!(p.hold(0.5 * fraction) < u);
            p.lever.preload_n *= 2.;
            assert!(p.hold(fraction) > u);
        }
    }

    // A thumb waits clear of a doorbell and comes back to ring it. The
    // height is a moment balance solved here by bisection: tendons about
    // the new pose against the ligament about the old one.
    #[test]
    fn g1_withdrawn_tip_rests_where_the_moments_balance_and_presses_as_before() {
        for clearance in [0.003, 0.008] {
            let new = || Press::new(1.1, false, 1.5, 0.0004, 0.003, 0.012);
            let run = |p: &mut Press, u: f64, n: usize| {
                for _ in 0..n {
                    p.advance([u, 0.], 0.00025, |u, a| (u - a) / 0.012);
                }
            };
            let mut p = new();
            p.withdraw(clearance);
            let (mut lo, mut hi) = (1.5 * p.posture_rad, 0.);
            for _ in 0..80 {
                let q = 0.5 * (lo + hi);
                let taut = |t: &Tendon| {
                    let x = t.prestretch_m - t.arm_m * (q - p.posture_rad);
                    t.arm_m * t.stiffness_n_m * x.max(0.)
                };
                let net = taut(&p.flexor) + taut(&p.extensor) - 0.12 * q - 15. * q.powi(3);
                if net > 0. { lo = q } else { hi = q }
            }
            run(&mut p, 0., 8000);
            let height = -p.state.angle_rad * p.lever.jacobian_m_rad;
            assert!((height + lo * p.lever.jacobian_m_rad).abs() < 1e-9);
            // Clear of the button, near the height asked for, and off it.
            assert!((height / clearance - 1.).abs() < 0.06, "{height}");
            assert_eq!([p.state.contact_n, p.state.slider_m], [0.; 2]);
            // Back in its pose it presses exactly as one that never left.
            p.withdraw(0.);
            run(&mut p, 0., 8000);
            let mut stayed = new();
            run(&mut stayed, 0., 16_000);
            for p in [&mut p, &mut stayed] {
                run(p, 0.4, 2000);
            }
            assert!(stayed.state.contact_n > 1.);
            assert!((p.state.contact_n - stayed.state.contact_n).abs() < 1e-9);
        }
    }
}
