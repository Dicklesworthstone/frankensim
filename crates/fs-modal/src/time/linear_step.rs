//! The mass-normalized oscillator q'' + loss q' + omega² q = force.
//! Coefficients are prepared once per fixed timestep. The same transition
//! serves work quadrature, held loads and two-polarization SIMD banks.

/// The existing entire-series transition, shared with the heat preparation.
/// All fields are dimensionless on the current preparation interval.
#[derive(Clone, Copy, Debug)]
pub(super) struct DampedTransition {
    pub angle: f64,
    pub drag: f64,
    pub b: f64,
    pub g: f64,
    pub position_retention: f64,
    pub velocity_retention: f64,
    pub position_decrement: f64,
    pub velocity_decrement: f64,
}
impl DampedTransition {
    pub fn small(angle: f64, drag: f64) -> Self {
        let stiffness = angle * angle;
        let mut previous = 0.0;
        let mut power = 1.0;
        let mut reciprocal_factorial = 1.0;
        let mut b = 1.0;
        let mut g = 0.5;
        // p_j = -drag*p_{j-1} - angle^2*p_{j-2};
        // B/h = sum p_j/(j+1)!, G/h^2 = sum p_j/(j+2)!.
        for j in 1..=18 {
            let next = -drag * power - stiffness * previous;
            previous = power;
            power = next;
            reciprocal_factorial /= f64::from(j + 1);
            b += power * reciprocal_factorial;
            g += power * reciprocal_factorial / f64::from(j + 2);
        }
        let position_decrement = stiffness * g;
        let velocity_decrement = position_decrement + drag * b;
        Self {
            angle,
            drag,
            b,
            g,
            position_decrement,
            velocity_decrement,
            position_retention: 1.0 - position_decrement,
            velocity_retention: 1.0 - velocity_decrement,
        }
    }

    pub fn double(&mut self) {
        let cross = (self.angle * self.b) * (self.angle * self.b);
        let next_position = self.position_retention * self.position_retention - cross;
        let next_velocity = self.velocity_retention * self.velocity_retention - cross;
        self.g = 0.25 * (self.g * (1.0 + self.position_retention) + self.b * self.b);
        self.b *= 0.5 * (self.position_retention + self.velocity_retention);
        self.angle *= 2.0;
        self.drag *= 2.0;
        self.position_decrement = (self.angle * self.angle) * self.g;
        self.velocity_decrement = self.position_decrement + self.drag * self.b;
        // Keep the original separate increments and retentions: subtraction
        // cannot recover both small attacks and exponentially small tails.
        self.position_retention = if self.position_decrement.abs() < 0.5 {
            1.0 - self.position_decrement
        } else {
            next_position
        };
        self.velocity_retention = if self.velocity_decrement.abs() < 0.5 {
            1.0 - self.velocity_decrement
        } else {
            next_velocity
        };
    }

    pub fn scaled(mut angle: f64, mut drag: f64) -> Self {
        debug_assert!(angle.is_finite() && drag.is_finite());
        let mut doublings = 0;
        while angle.abs().max(drag.abs()) > 0.25 {
            angle *= 0.5;
            drag *= 0.5;
            doublings += 1;
        }
        let mut transition = Self::small(angle, drag);
        for _ in 0..doublings {
            transition.double();
        }
        transition
    }
}

/// Transition on the energy coordinates (u, v) = (omega q, q').
/// Force is held constant at each step. A zero-frequency coordinate
/// requires the displacement form in the general time-domain solver.
#[derive(Clone, Copy, Debug)]
pub struct EnergyStep {
    /// Displacement retention.
    pub a: f64,
    /// Velocity to displacement gain. The reverse gain has opposite sign.
    pub b: f64,
    /// Velocity retention.
    pub d: f64,
}

impl EnergyStep {
    /// First-order pole shift for a weakly mobile support. `reaction` is
    /// force per unit omega*q. Supply the real and imaginary parts of the
    /// support velocity per applied force (m/s/N, exp(i omega t)) at the
    /// unloaded angular frequency. The cycle-averaged power lost is
    /// Re(Y) times the mean squared reaction. Positive compliance lowers
    /// the frequency. No coupling between different modes is retained.
    pub fn on_support(
        omega: f64,
        loss: f64,
        rate_hz: f64,
        reaction: f64,
        [conductance, susceptance]: [f64; 2],
    ) -> Option<Self> {
        if !(omega > 0. && loss >= 0. && conductance >= 0.) {
            return None;
        }
        let drag = loss + reaction * reaction * conductance;
        let shifted = omega - reaction * reaction * susceptance * 0.5;
        Self::new(shifted, drag, rate_hz)
    }

    /// Positive angular frequency (rad/s), nonnegative viscous decay
    /// coefficient (1/s) and a fixed clock in steps per second.
    pub fn new(omega: f64, loss: f64, rate_hz: f64) -> Option<Self> {
        let angle = omega / rate_hz;
        let drag = loss / rate_hz;
        if !(omega > 0.
            && loss >= 0.
            && rate_hz > 0.
            && angle > 0.
            && angle.is_finite()
            && drag.is_finite())
        {
            return None;
        }
        let gamma = loss * 0.5;
        let wd2 = omega * omega - gamma * gamma;
        // The closed form preserves the established arithmetic order on
        // ordinary oscillatory modes. The entire series handles coalescing
        // poles, strong damping and overflow in unscaled squared frequencies.
        let map = if wd2.is_finite() && wd2 > omega * omega * 1e-10 {
            let wd = wd2.sqrt();
            let (s, c) = (wd / rate_hz).sin_cos();
            let r = (-gamma / rate_hz).exp();
            let h = r * s / wd;
            Self {
                a: r * c + gamma * h,
                b: omega * h,
                d: r * c - gamma * h,
            }
        } else {
            let flow = DampedTransition::scaled(angle, drag);
            Self {
                a: flow.position_retention,
                b: angle * flow.b,
                d: flow.velocity_retention,
            }
        };
        [map.a, map.b, map.d]
            .iter()
            .all(|x| x.is_finite())
            .then_some(map)
    }

    /// Use a held equilibrium in energy coordinates, u_eq = force / omega.
    #[inline]
    pub fn advance(self, u: f64, v: f64, equilibrium: f64) -> [f64; 2] {
        let q = u - equilibrium;
        [
            self.a * q + self.b * v + equilibrium,
            self.d * v - self.b * q,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_machine_mount_power_and_compliance() {
        // Unit modal mass, F = 4 u. A dashpot with c = 8 N s/m absorbs
        // <F²>/c = 2 E per second. At t = 1 the free velocity envelope
        // is exp(-1). The damped frequency is exactly one revolution/s.
        let turn = std::f64::consts::TAU;
        let w = turn.hypot(1.);
        let step = EnergyStep::on_support(w, 0., 1., 4., [1. / 8., 0.]).unwrap();
        let [u, v] = step.advance(0., 1., 0.);
        assert!(u.abs() < 1e-14 && (v - (-1_f64).exp()).abs() < 1e-14);
        // A compliant mount of stiffness 800 N/m in series with an
        // 8 N/m spring lowers its frequency by 0.5% to first order.
        let w = 8_f64.sqrt();
        let spring = EnergyStep::on_support(w, 0., 1., -w, [0., w / 800.]).unwrap();
        assert!((spring.b - (0.995 * w).sin()).abs() < 1e-14);
        assert!(EnergyStep::on_support(w, 0., 1., 1., [-1., 0.]).is_none());
        assert!(EnergyStep::on_support(w, 0., 1., 1., [0., 2. * w]).is_none());
    }

    #[test]
    fn g1_loaded_isolator_across_critical_damping() {
        // Held unit equilibrium, initially at rest. At critical damping
        // u(t)=1-(1+omega*t) exp(-omega*t). Double and distinct poles use
        // the same integrator without a discriminant singularity.
        let omega = 20.;
        for ratio in [0., 0.1, 0.999999999999, 1., 1.000000000001, 2., 25.] {
            let step = EnergyStep::new(omega, 2. * ratio * omega, 2000.).unwrap();
            let mut q = [0., 0.];
            let mut energy = 1.;
            for k in 1..=500 {
                q = step.advance(q[0], q[1], 1.);
                let e = (q[0] - 1.).powi(2) + q[1] * q[1];
                assert!(e <= energy + 1e-14);
                energy = e;
                if (ratio - 1.).abs() < 1e-10 {
                    let t = f64::from(k) / 100.;
                    assert!((q[0] - (1. - (1. + t) * (-t).exp())).abs() < 2e-12);
                    assert!((q[1] - t * (-t).exp()).abs() < 2e-12);
                }
            }
            let single = EnergyStep::new(omega, 2. * ratio * omega, 4.).unwrap();
            let once = single.advance(0., 0., 1.);
            assert!((q[0] - once[0]).hypot(q[1] - once[1]) < 3e-13);
        }
        assert!(EnergyStep::new(1., -1., 2000.).is_none());
        assert!(EnergyStep::new(0., 1., 2000.).is_none());
    }
}
