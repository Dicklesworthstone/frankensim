//! Two force taps on a tensioned Euler–Bernoulli span between wave ports.
//! The ends translate and transmit shear, with zero moment. Use this local
//! model where a flexible delay would miss the near field of a point load.
//! The adjoining guides still use their long-wave characteristic impedance.
//! Examples include a local belt guide, a cable clamp and a pair of
//! inspection rollers on a tensioned web.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

// Orthogonal change of basis for the end velocities, tap velocities AND
// their dual forces. With symmetric tap placement each parity is independent.
fn parity([a, b]: [f64; 2]) -> [f64; 2] {
    [(a + b) * FRAC_1_SQRT_2, (a - b) * FRAC_1_SQRT_2]
}

#[derive(Clone)]
struct Mode {
    tap: f64,
    inertia: f64,
    coupling: f64,
    stiffness: f64,
    mobility: f64,
    q: f64,
    v: f64,
    free: f64,
}

#[derive(Clone)]
struct Sector {
    modes: Vec<Mode>,
    impedance: f64,
    end: Mode,
    mobility: f64,
}

#[derive(Clone)]
pub struct GuideSpan {
    sectors: [Sector; 2],
    rate: f64,
}

impl GuideSpan {
    /// Length, tap separation (m), tension (N), line density (kg/m),
    /// flexural rigidity (N m²), loss factors, Hz and number of sine modes.
    /// The two endpoint coordinates are in addition to the sine modes.
    pub fn new(
        [length, separation]: [f64; 2],
        [tension, density, ei]: [f64; 3],
        [stretch_loss, bend_loss]: [f64; 2],
        rate: f64,
        count: usize,
    ) -> Self {
        assert!(length > separation && separation > 0. && tension > 0. && density > 0.);
        assert!(ei >= 0. && stretch_loss >= 0. && bend_loss >= 0.);
        assert!(rate > 0. && (2..=256).contains(&count));
        // Linear end lifts (1, 1-2x/L)/√2 plus sin(nπx/L), just as in
        // pinned_guide. Only the mass has end/interior cross terms. Keep
        // them: dropping them would count a rigid translation twice.
        let mass = density * length;
        let impedance = (tension * density).sqrt();
        let sectors = std::array::from_fn(|j| {
            let mut end = Mode {
                tap: if j == 0 { 1. } else { separation / length },
                inertia: rate * mass / (1 + 2 * j) as f64,
                coupling: 0.,
                stiffness: 2. * j as f64 * tension / length,
                mobility: 0.,
                q: 0.,
                v: 0.,
                free: 0.,
            };
            let mut diagonal = impedance + end.inertia + end.stiffness / (2. * rate);
            let mut mobility = 0.;
            let mut modes = Vec::with_capacity(count.div_ceil(2));
            for n in (1 + j..=count).step_by(2) {
                let angle = n as f64 * PI;
                let k2 = (angle / length).powi(2);
                let stress = tension + ei * k2;
                let omega = (k2 * stress / density).sqrt();
                let loss = (tension * stretch_loss + ei * k2 * bend_loss) / stress;
                let stiffness = 0.5 * mass * omega * omega;
                let inertia = rate * mass;
                let damping = 0.5 * mass * omega * loss;
                let y = 1. / (inertia + damping + stiffness / (2. * rate));
                let tap = SQRT_2 * (0.5 * angle * (1. - separation / length)).sin();
                let coupling = 2. * rate * mass * SQRT_2 / angle;
                // Schur complement of 2M/dt + C + dt K/2 + Z at the end.
                diagonal -= coupling * coupling * y;
                end.tap -= tap * coupling * y;
                mobility += tap * tap * y;
                modes.push(Mode {
                    tap,
                    inertia,
                    coupling,
                    stiffness,
                    mobility: y,
                    q: 0.,
                    v: 0.,
                    free: 0.,
                });
            }
            assert!(diagonal > 0. && diagonal.is_finite());
            end.mobility = 1. / diagonal;
            mobility += end.tap * end.tap * end.mobility;
            assert!(mobility > 0. && mobility.is_finite());
            Sector {
                modes,
                impedance,
                end,
                mobility,
            }
        });
        Self { sectors, rate }
    }

    /// Free tap velocities and diagonal / off-diagonal mobility (m/s/N)
    /// for simultaneous contact. Does not advance the mechanical state.
    pub fn predict(&mut self, incident: [f64; 2]) -> ([f64; 2], f64, f64) {
        let a = parity(incident);
        let free = std::array::from_fn(|j| {
            let s = &mut self.sectors[j];
            let e = &mut s.end;
            let mut rhs = 2. * s.impedance * a[j] + e.inertia * e.v - e.stiffness * e.q;
            let mut speed = 0.;
            for m in &mut s.modes {
                m.free = m.mobility * (m.inertia * m.v + m.coupling * e.v - m.stiffness * m.q);
                rhs += m.coupling * (m.v - m.free);
                speed += m.tap * m.free;
            }
            e.free = e.mobility * rhs;
            speed + e.tap * e.free
        });
        let [y, z] = self.sectors.each_ref().map(|s| s.mobility);
        (parity(free), 0.5 * (y + z), 0.5 * (y - z))
    }

    /// Commit the midpoint step. At either end v = a + b and F = Z(a-b)
    /// so the work entering from the guide is dt Z(a²-b²).
    pub fn accept(&mut self, incident: [f64; 2], force: [f64; 2]) -> [f64; 2] {
        let f = parity(force);
        let ends = std::array::from_fn(|j| {
            let s = &mut self.sectors[j];
            let e = &mut s.end;
            let v = e.free + e.mobility * e.tap * f[j];
            e.q += v / self.rate;
            e.v = 2. * v - e.v;
            for m in &mut s.modes {
                let mid = m.free + m.mobility * (m.tap * f[j] - m.coupling * v);
                m.q += mid / self.rate;
                m.v = 2. * mid - m.v;
            }
            v
        });
        let v = parity(ends);
        [v[0] - incident[0], v[1] - incident[1]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 48_000.;
    const LENGTH: f64 = 0.023;
    const GAP: f64 = 0.007506;
    const T: f64 = 120.;
    const MASS: f64 = 0.006;
    const EI: f64 = 0.000303;

    fn span(count: usize, loss: f64) -> GuideSpan {
        GuideSpan::new([LENGTH, GAP], [T, MASS, EI], [loss; 2], RATE, count)
    }

    fn energy(guide: &GuideSpan) -> f64 {
        let mut total = 0.;
        for s in &guide.sectors {
            let e = &s.end;
            total += e.inertia * e.v * e.v / (2. * RATE) + e.stiffness * e.q * e.q;
            for m in &s.modes {
                total += m.stiffness * m.q * m.q
                    + (m.inertia * m.v * m.v + 2. * m.coupling * e.v * m.v) / (2. * RATE);
            }
        }
        total / 2.
    }

    #[test]
    fn g0_simultaneous_work_includes_both_taps_and_both_incident_waves() {
        for loss in [0., 0.01] {
            let mut s = span(24, loss);
            let mut work = 0.;
            for k in 0..1200 {
                let t = k as f64;
                let incident = [0.1 * (t * 0.063).sin(), -0.05 * (t * 0.29).cos()];
                let f = [0.2 * (t * 0.37).cos(), -0.15 * (t * 0.16).sin()];
                let (free, y, link) = s.predict(incident);
                assert!(y > link.abs());
                let outgoing = s.accept(incident, f);
                for i in 0..2 {
                    let v = free[i] + y * f[i] + link * f[i ^ 1];
                    let flux = (T * MASS).sqrt() * (incident[i].powi(2) - outgoing[i].powi(2));
                    work += (v * f[i] + flux) / RATE;
                }
                let heat = work - energy(&s);
                assert!(heat >= -1e-15);
                if loss == 0. {
                    assert!(heat.abs() < 1e-15);
                }
            }
            if loss > 0. {
                assert!(work > energy(&s));
            }
        }
    }

    #[test]
    fn g1_both_pinned_compliances_converge_to_the_beam_green_function() {
        let ell = (EI / T).sqrt();
        let x = (LENGTH - GAP) / 2.;
        let green = |y: f64| {
            (x * (LENGTH - y) / LENGTH
                - ell * (x / ell).sinh() * ((LENGTH - y) / ell).sinh() / (LENGTH / ell).sinh())
                / T
        };
        for (j, sign) in [1., -1.].into_iter().enumerate() {
            let exact = green(x) + sign * green(LENGTH - x);
            let error = |count| {
                let s = span(count, 0.);
                let compliance: f64 = s.sectors[j]
                    .modes
                    .iter()
                    .map(|m| m.tap * m.tap / m.stiffness)
                    .sum();
                (compliance / exact - 1.).abs()
            };
            assert!(error(24) < error(12) / 4.);
            assert!(error(24) < 0.001);
        }
    }
}
