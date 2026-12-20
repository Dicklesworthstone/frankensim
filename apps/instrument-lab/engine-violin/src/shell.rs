//! Tangential bridge ports of the Concert shell. The bridge is solved implicitly
//! with the two spans at each notch. Accumulating only next-step history in the
//! hot loop lets us recover all four velocities from force balance.
use super::RATE;
pub type Four = [f64; 4];
type Matrix = [Four; 4];
fn dot(a: Four, b: Four) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

struct Mode {
    shape: Four,
    b: f64,
    a1: f64,
    a2: f64,
    s: f64,
    t: f64,
}

pub struct Shell {
    modes: Vec<Mode>,
    inverse: Matrix,
    history: Four,
    mobility: Four,
}

impl Shell {
    pub fn new(rows: &[f64], z: Four) -> Self {
        let modes: Vec<_> = rows
            .chunks_exact(6)
            .map(|row| {
                let omega = row[0];
                let loss = row[1];
                let w = omega / RATE;
                let alpha = w.sin() * loss / (2. * omega);
                Mode {
                    shape: row[2..].try_into().unwrap(),
                    b: alpha / (loss * (1. + alpha)),
                    a1: 2. * w.cos() / (1. + alpha),
                    a2: (alpha - 1.) / (alpha + 1.),
                    s: 0.,
                    t: 0.,
                }
            })
            .collect();
        // Solve (diag(1/2Z) + sum b p pᵀ) f = incoming - history.
        // Symmetric positive definite, so no row pivot is needed.
        let mobility = z.map(|x| 0.5 / x);
        let mut a = [[0.; 4]; 4];
        let mut inverse = [[0.; 4]; 4];
        for i in 0..4 {
            a[i][i] = mobility[i];
            inverse[i][i] = 1.;
            for j in 0..4 {
                for m in &modes {
                    a[i][j] += m.b * m.shape[i] * m.shape[j];
                }
            }
        }
        for i in 0..4 {
            let pivot = a[i][i];
            for k in 0..4 {
                a[i][k] /= pivot;
                inverse[i][k] /= pivot;
            }
            for j in 0..4 {
                if j == i {
                    continue;
                }
                let w = a[j][i];
                for k in 0..4 {
                    a[j][k] -= w * a[i][k];
                    inverse[j][k] -= w * inverse[i][k];
                }
            }
        }
        Self {
            modes,
            inverse,
            history: [0.; 4],
            mobility,
        }
    }

    #[inline]
    pub fn step(&mut self, incoming: Four) -> (Four, Four) {
        let rhs = std::array::from_fn(|i| incoming[i] - self.history[i]);
        let force = self.inverse.map(|r| dot(r, rhs));
        let mut history = [0.; 4];
        for m in &mut self.modes {
            let drive = m.b * dot(force, m.shape);
            let speed = drive + m.s;
            m.s = m.a1 * speed + m.t;
            m.t = m.a2 * speed - drive;
            for (h, c) in history.iter_mut().zip(m.shape) {
                *h += c * m.s;
            }
        }
        self.history = history;
        let velocity = std::array::from_fn(|i| incoming[i] - self.mobility[i] * force[i]);
        (force, velocity)
    }
    pub fn clear(&mut self) {
        self.history = [0.; 4];
        for m in &mut self.modes {
            m.s = 0.;
            m.t = 0.;
        }
    }
}
