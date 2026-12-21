//! Coupled flexion and unilateral contact on a spring-loaded slider.
use crate::pulp::Relaxing;

// Index study. Rows in order are link lengths (m), masses (kg), deep
// flexor and extensor arms (m), rest angles (rad) and the finger and
// opposed-thumb joint ratios. The numeric table is also a Rust array.
const INDEX: [[f64; 3]; 7] = include!("../../../data/anatomy/human/flexion.json");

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
                relaxation_s: 0.006,
                relaxed_n_m: 220.,
                transient_n_m: 420.,
                cubic_n_m3: 1.2e8,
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
        }
    }

    /// Signed resistance to bending away from rest.
    pub fn ligament_nm(&self) -> f64 {
        let q = self.state.angle_rad;
        q * (0.12 + 15. * q * q)
    }

    /// One mechanical substep. Drives are normalized excitation, and the
    /// supplied activation law returns inverse seconds given drive and state.
    pub fn advance(&mut self, drive: [f64; 2], dt_s: f64, rate: impl Fn(f64, f64) -> f64) {
        self.flex += dt_s * rate(drive[0], self.flex);
        self.extend += dt_s * rate(drive[1], self.extend);
        let q = self.state.angle_rad;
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
}
