//! Travelling load on a uniform, simply supported span. SI units.
//!
//! Mass-normalized sine modes as in fs-couple's FiberRibbon. For transverse
//! motion the two restoring coefficients are prestress and flexural rigidity
//! (fs_nlmodal::prestressed_beam_omega). For extension use EA and zero.
//! The moving point samples the existing field, with no remeshing. A prescribed
//! sweep can do work. It is distinct from the local material velocity.
use std::f64::consts::PI;

#[derive(Clone)]
pub struct MovingSpan {
    modes: Vec<Mode>,
    rate: f64,
    scale: f64,
    gap: f64,
    displacement: Option<f64>,
}

#[derive(Clone)]
struct Mode {
    omega2: f64,
    participation: f64,
    mobility: f64,
    q: f64,
    v: f64,
    shape: f64,
    free: f64,
}

impl MovingSpan {
    /// `mass` is the mass of the entire span. `rate` is steps per second.
    /// Quality factor Q sets the viscous decay coefficient ω/Q in each mode.
    pub fn new(
        rate: f64,
        length: f64,
        mass: f64,
        tension: f64,
        ei: f64,
        quality: f64,
        count: usize,
    ) -> Self {
        assert!(
            [rate, length, mass, quality]
                .iter()
                .all(|x| x.is_finite() && *x > 0.)
        );
        assert!(tension >= 0. && ei >= 0. && count > 0);
        let modes = (1..=count)
            .map(|n| {
                let k2 = (PI * n as f64 / length).powi(2);
                let omega2 = (tension + ei * k2) * k2 * length / mass;
                let loss = omega2.sqrt() / quality;
                assert!(omega2 > 0. && omega2.sqrt() < PI * rate && loss.is_finite());
                Mode {
                    omega2,
                    // Integral of mass density times mode shape. Common support
                    // acceleration excites only odd modes.
                    participation: if n % 2 == 1 {
                        2. * (2. * mass).sqrt() / (n as f64 * PI)
                    } else {
                        0.
                    },
                    // Implicit midpoint, unit modal mass.
                    mobility: 1. / (2. * rate + loss + omega2 / (2. * rate)),
                    q: 0.,
                    v: 0.,
                    shape: 0.,
                    free: 0.,
                }
            })
            .collect();
        Self {
            modes,
            rate,
            scale: (2. / mass).sqrt(),
            gap: 0.,
            displacement: None,
        }
    }

    /// Lag relative to the supports. Predict at x/L, returning free midpoint
    /// velocity, driving-point mobility and initial displacement. Pass the
    /// external point force to accept() once the coupled forces are known.
    pub fn predict(&mut self, fraction: f64, acceleration: f64) -> [f64; 3] {
        assert!((0.0..=1.).contains(&fraction));
        let (sin, cos) = (PI * fraction).sin_cos();
        let (mut prev, mut shape) = (0., self.scale * sin);
        let (mut y, mut displacement, mut velocity) = (0., 0., 0.);
        for m in &mut self.modes {
            m.shape = shape;
            m.free = m.mobility
                * (2. * self.rate * m.v - m.omega2 * m.q + m.participation * acceleration);
            displacement += shape * m.q;
            velocity += shape * m.free;
            y += shape * shape * m.mobility;
            (prev, shape) = (shape, 2. * cos * shape - prev);
        }
        [velocity, y, displacement]
    }

    pub fn accept(&mut self, force: f64) -> f64 {
        let mut next = 0.;
        for m in &mut self.modes {
            let mid = m.free + m.mobility * m.shape * force;
            m.q += mid / self.rate;
            m.v = 2. * mid - m.v;
            next += m.shape * m.q;
        }
        next
    }

    /// One-sided contact against another port of speed free + mobility*N.
    /// The imposed load acts at the contact station. A zero drive commands
    /// lift. The span then rings freely until reseated at zero clearance.
    pub fn press(&mut self, fraction: f64, drive: f64, free: f64, mobility: f64) -> f64 {
        assert!(drive >= 0. && mobility > 0.);
        if drive == 0. {
            self.gap = 0.;
            self.displacement = None;
            for m in &mut self.modes {
                let mid = m.mobility * (2. * self.rate * m.v - m.omega2 * m.q);
                m.q += mid / self.rate;
                m.v = 2. * mid - m.v;
            }
            return 0.;
        }
        let [velocity, y, displacement] = self.predict(fraction, 0.);
        // Sweeping the old deflection changes clearance even at rest.
        let sweep = displacement - self.displacement.unwrap_or(displacement);
        let closing = velocity + y * drive - free + (sweep - self.gap) * self.rate;
        self.gap = (-closing / self.rate).max(0.);
        let reaction = closing.max(0.) / (y + mobility);
        self.displacement = Some(self.accept(drive - reaction));
        reaction
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn energy(span: &MovingSpan) -> f64 {
        span.modes
            .iter()
            .map(|m| 0.5 * (m.v * m.v + m.omega2 * m.q * m.q))
            .sum()
    }

    #[test]
    fn g1_static_deflection_converges_to_taut_cable_and_pinned_beam() {
        // At midspan under unit load the exact compliances are
        // L/(4T) for a cable and L³/(48EI) for an unloaded beam.
        for (t, ei, exact) in [(125., 0., 2. / 500.), (0., 0.2, 8. / 9.6)] {
            let mut previous = 1.;
            for count in [4, 16, 64] {
                let mut span = MovingSpan::new(48000., 2., 1., t, ei, 12., count);
                span.predict(0.5, 0.);
                let compliance: f64 = span.modes.iter().map(|m| m.shape.powi(2) / m.omega2).sum();
                let error = (compliance / exact - 1.).abs();
                assert!(error < previous);
                previous = error;
            }
            assert!(previous < if ei == 0. { 0.007 } else { 1e-6 });
        }
    }

    #[test]
    fn g0_accelerating_support_and_moving_force_balance_work() {
        let mut span = MovingSpan::new(12000., 1.2, 0.07, 30., 0.001, 8., 18);
        for i in 0..600 {
            let x = 0.2 + i as f64 / 1000.;
            let acceleration = (0.05 * i as f64).sin();
            let force = (0.02 * i as f64).cos();
            let old = span.clone();
            let [free, y, q] = span.predict(x, acceleration);
            let next = span.accept(force);
            assert!(((next - q) * span.rate - free - y * force).abs() < 1e-12);
            let mut work = force * (next - q);
            for (j, (a, b)) in old.modes.iter().zip(&span.modes).enumerate() {
                let speed = (a.v + b.v) / 2.;
                let k = PI * (j + 1) as f64;
                let base = (2. * 0.07_f64).sqrt() * (1. - k.cos()) / k;
                work += (acceleration * base - b.omega2.sqrt() * speed / 8.) * speed / span.rate;
            }
            assert!((energy(&span) - energy(&old) - work).abs() < 1e-15);
        }
    }

    #[test]
    fn g0_moving_contact_separates_returns_and_rings_during_lift() {
        let mut span = MovingSpan::new(24000., 1., 0.05, 60., 0., 16., 12);
        let mut returned = false;
        for i in 0..300 {
            let (x, drive, mobility) = (0.4 + i as f64 / 2000., 1., 0.15);
            let free = if (50..70).contains(&i) { 1. } else { -0.03 };
            let old_gap = span.gap;
            let old_q = span.displacement.unwrap_or(0.);
            let reaction = span.press(x, drive, free, mobility);
            let gap = old_gap + (free + mobility * reaction) / span.rate
                - (span.displacement.unwrap() - old_q);
            assert!((span.gap - gap).abs() < 1e-16);
            assert!(span.gap >= 0. && reaction >= 0. && span.gap * reaction == 0.);
            returned |= old_gap > 0. && reaction > 0.;
        }
        assert!(returned);
        let stored = energy(&span);
        assert_eq!(span.press(0.6, 0., -1., 0.15), 0.);
        assert!(energy(&span) > 0. && energy(&span) < stored);
        assert!(span.displacement.is_none());
    }
}
