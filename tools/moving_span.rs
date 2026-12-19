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
    seats: [Seat; 4],
}

#[derive(Clone, Copy, Default)]
struct Seat {
    gap: f64,
    displacement: Option<f64>,
}

#[derive(Clone, Copy)]
pub struct Contact {
    pub fraction: f64,
    pub drive: f64,
    pub free: f64,
    pub mobility: f64,
}

impl Seat {
    fn closing(self, port: Contact, [speed, y, displacement]: [f64; 3], rate: f64) -> f64 {
        // Sweeping the old deflection changes clearance even at rest.
        let sweep = displacement - self.displacement.unwrap_or(displacement);
        speed + y * port.drive - port.free + (sweep - self.gap) * rate
    }
}

#[derive(Clone)]
struct Mode {
    omega2: f64,
    participation: f64,
    mobility: f64,
    q: f64,
    v: f64,
    shape: f64,
    other: f64,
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
                    other: 0.,
                    free: 0.,
                }
            })
            .collect();
        Self {
            modes,
            rate,
            scale: (2. / mass).sqrt(),
            seats: [Seat::default(); 4],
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

    /// After predict(), project the same free field at a second station.
    /// The off-diagonal mobility is reciprocal.
    pub fn second(&mut self, fraction: f64) -> ([f64; 3], f64) {
        assert!((0.0..=1.).contains(&fraction));
        let (sin, cos) = (PI * fraction).sin_cos();
        let (mut prev, mut shape) = (0., self.scale * sin);
        let (mut other, mut cross) = ([0.; 3], 0.);
        for m in &mut self.modes {
            m.other = shape;
            other[0] += shape * m.free;
            other[1] += shape * shape * m.mobility;
            other[2] += shape * m.q;
            cross += m.shape * shape * m.mobility;
            (prev, shape) = (shape, 2. * cos * shape - prev);
        }
        (other, cross)
    }

    pub fn accept_pair(&mut self, first: f64, second: f64) -> [f64; 2] {
        let (mut x, mut y) = (0., 0.);
        for m in &mut self.modes {
            let force = m.shape * first + m.other * second;
            let mid = m.free + m.mobility * force;
            m.q += mid / self.rate;
            m.v = 2. * mid - m.v;
            x += m.shape * m.q;
            y += m.other * m.q;
        }
        [x, y]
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
        self.press_contacts([Contact {
            fraction,
            drive,
            free,
            mobility,
        }])[0]
    }

    /// One ribbon, with at most two strings under the hair at a time.
    /// Each string keeps its own clearance. The field advances exactly once.
    pub fn press_contacts<const N: usize>(&mut self, ports: [Contact; N]) -> [f64; N] {
        self.press_unloading(ports, None)
    }

    /// A departing string can still support the ribbon under its own
    /// elastic reaction, even though its share of the hand force is zero.
    pub fn press_unloading<const N: usize>(
        &mut self,
        ports: [Contact; N],
        departing: Option<usize>,
    ) -> [f64; N] {
        let mut reactions = [0.; N];
        let mut active = ports.iter().enumerate().filter_map(|(i, p)| {
            assert!(p.drive >= 0. && p.mobility > 0.);
            if p.drive == 0. && departing != Some(i) {
                self.seats[i] = Seat::default();
                None
            } else {
                Some(i)
            }
        });
        let Some(i) = active.next() else {
            for m in &mut self.modes {
                let mid = m.mobility * (2. * self.rate * m.v - m.omega2 * m.q);
                m.q += mid / self.rate;
                m.v = 2. * mid - m.v;
            }
            return reactions;
        };
        let second = active.next();
        assert!(
            active.next().is_none(),
            "more than two strings under the hair"
        );
        let p = ports[i];
        let first = self.predict(p.fraction, 0.);
        let closing = self.seats[i].closing(p, first, self.rate);
        let a = first[1] + p.mobility;
        let Some(j) = second else {
            reactions[i] = closing.max(0.) / a;
            self.seats[i] = Seat {
                gap: (-closing / self.rate).max(0.),
                displacement: Some(self.accept(p.drive - reactions[i])),
            };
            return reactions;
        };

        let q = ports[j];
        let (other, cross) = self.second(q.fraction);
        let b = other[1] + q.mobility;
        let u = closing + cross * q.drive;
        let v = self.seats[j].closing(q, other, self.rate) + cross * p.drive;
        // rate * gap = [a cross; cross b] N - [u v]. The string
        // mobilities make this positive definite. Try each active set.
        let (left, right) = if u <= 0. && v <= 0. {
            (0., 0.)
        } else if u > 0. && v <= cross * (u / a) {
            (u / a, 0.)
        } else if v > 0. && u <= cross * (v / b) {
            (0., v / b)
        } else {
            let det = a * b - cross * cross;
            (
                ((b * u - cross * v) / det).max(0.),
                ((a * v - cross * u) / det).max(0.),
            )
        };
        let [x, y] = self.accept_pair(p.drive - left, q.drive - right);
        for (k, load, displacement, residual) in [
            (i, left, x, cross * right - u),
            (j, right, y, cross * left - v),
        ] {
            reactions[k] = load;
            self.seats[k] = Seat {
                gap: if load > 0. {
                    0.
                } else {
                    residual.max(0.) / self.rate
                },
                displacement: Some(displacement),
            };
        }
        reactions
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
    fn g0_two_strings_share_work_and_separate_independently() {
        let mut span = MovingSpan::new(48000., 0.61, 0.0062, 70., 2.108e-4, 20., 64);
        let mut sets = [false; 4];
        for t in 0..600 {
            let x = 0.44 + t as f64 / 100000.;
            let ports = [0., 0.016].map(|offset| Contact {
                fraction: x + offset / 0.61,
                drive: 0.8,
                free: if (50..90).contains(&t) && offset == 0.
                    || (80..140).contains(&t) && offset > 0.
                {
                    0.8
                } else {
                    -0.02
                },
                mobility: 0.25,
            });
            let old = span.clone();
            let loads = span.press_contacts(ports);
            sets[usize::from(loads[0] > 0.) + 2 * usize::from(loads[1] > 0.)] = true;
            let mut work = 0.;
            for (i, port) in ports.iter().enumerate() {
                let mut delta = 0.;
                let mut next = 0.;
                for (n, (a, b)) in old.modes.iter().zip(&span.modes).enumerate() {
                    let shape = span.scale * (PI * (n + 1) as f64 * port.fraction).sin();
                    delta += shape * (b.q - a.q);
                    next += shape * b.q;
                }
                let gap = old.seats[i].gap + (port.free + port.mobility * loads[i]) / span.rate
                    - (next - old.seats[i].displacement.unwrap_or(0.));
                assert!((span.seats[i].gap - gap).abs() < 1e-14);
                assert!(loads[i] >= 0. && span.seats[i].gap >= 0.);
                assert_eq!(loads[i] * span.seats[i].gap, 0.);
                work += (port.drive - loads[i]) * delta;
            }
            for (a, b) in old.modes.iter().zip(&span.modes) {
                work -= b.omega2.sqrt() / 20. * ((a.v + b.v) / 2.).powi(2) / span.rate;
            }
            assert!((energy(&span) - energy(&old) - work).abs() < 1e-15);
        }
        assert_eq!(sets, [true; 4]);
    }

    #[test]
    fn g3_a_crossing_transmits_load_in_either_direction_and_remembers_the_old_string() {
        let span = MovingSpan::new(48000., 0.61, 0.0062, 70., 2.108e-4, 20., 64);
        let a = Contact {
            fraction: 0.4,
            drive: 1.,
            free: 0.,
            mobility: 0.2,
        };
        let b = Contact {
            fraction: 0.426,
            drive: 0.5,
            ..a
        };
        let mut bow = span.clone();
        let [left, right] = bow.press_contacts([a, b]);
        let [r, l] = span.clone().press_contacts([b, a]);
        assert!((r - right).abs() + (l - left).abs() < 1e-14);
        let lift = Contact { drive: 0., ..a };
        let isolated = span.clone().press_contacts([lift, b])[1];
        assert_eq!(
            isolated,
            span.clone().press(b.fraction, b.drive, b.free, b.mobility)
        );
        assert!((right - isolated).abs() > 1e-6);
        let mut solo = span;
        solo.press_contacts([lift, b]);
        let [off, next] = bow.press_contacts([lift, b]);
        assert_eq!(off, 0.);
        assert!((next - solo.press_contacts([lift, b])[1]).abs() > 1e-6);
    }

    #[test]
    fn g0_moving_contact_separates_returns_and_rings_during_lift() {
        let mut span = MovingSpan::new(24000., 1., 0.05, 60., 0., 16., 12);
        let mut returned = false;
        for i in 0..300 {
            let (x, drive, mobility) = (0.4 + i as f64 / 2000., 1., 0.15);
            let free = if (50..70).contains(&i) { 1. } else { -0.03 };
            let old_gap = span.seats[0].gap;
            let old_q = span.seats[0].displacement.unwrap_or(0.);
            let reaction = span.press(x, drive, free, mobility);
            let gap = old_gap + (free + mobility * reaction) / span.rate
                - (span.seats[0].displacement.unwrap() - old_q);
            let seat = span.seats[0];
            assert!((seat.gap - gap).abs() < 1e-16);
            assert!(seat.gap >= 0. && reaction >= 0. && seat.gap * reaction == 0.);
            returned |= old_gap > 0. && reaction > 0.;
        }
        assert!(returned);
        let stored = energy(&span);
        assert_eq!(span.press(0.6, 0., -1., 0.15), 0.);
        assert!(energy(&span) > 0. && energy(&span) < stored);
        assert!(span.seats[0].displacement.is_none());
    }
}
