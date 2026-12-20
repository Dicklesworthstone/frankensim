//! Mechanical inputs for spring-return controls. The lever can receive any
//! torque. Neither pressure nor acoustic state enters these interface laws.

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
        let linear = self.relaxed_n_m * depth + self.transient_n_m * (depth - s.relaxation_m);
        s.contact_n = (linear + self.cubic_n_m3 * depth.powi(3)).max(0.);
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
    pub fn torque_nm(&self, angle_rad: f64, activation: f64) -> f64 {
        let stretch = self.prestretch_m + self.excursion_m * activation - self.arm_m * angle_rad;
        self.arm_m * (self.stiffness_n_m * stretch.max(0.))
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
