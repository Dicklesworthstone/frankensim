//! Tangential and normal bridge ports of the Concert shell. The bridge is solved implicitly
//! with the two spans at each notch. Accumulating only next-step history in the
//! hot loop lets us recover all eight velocities from force balance.
use super::RATE;
pub type Ports = [f64; 8];
type Matrix = [Ports; 8];
fn dot(a: Ports, b: Ports) -> f64 {
    a[0] * b[0]
        + a[1] * b[1]
        + a[2] * b[2]
        + a[3] * b[3]
        + a[4] * b[4]
        + a[5] * b[5]
        + a[6] * b[6]
        + a[7] * b[7]
}

struct Mode {
    shape: Ports,
    b: f64,
    a1: f64,
    a2: f64,
    s: f64,
    t: f64,
}

pub struct Shell {
    modes: Vec<Mode>,
    inverse: Matrix,
    history: Ports,
    mobility: Ports,
}

impl Shell {
    pub fn new(rows: &[f64], z: Ports) -> Self {
        let modes: Vec<_> = rows
            .as_chunks::<10>()
            .0
            .iter()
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
        let mut a = [[0.; 8]; 8];
        let mut inverse = [[0.; 8]; 8];
        for i in 0..8 {
            a[i][i] = mobility[i];
            inverse[i][i] = 1.;
            for (j, value) in a[i].iter_mut().enumerate() {
                for m in &modes {
                    *value += m.b * m.shape[i] * m.shape[j];
                }
            }
        }
        for i in 0..8 {
            let pivot = a[i][i];
            for k in 0..8 {
                a[i][k] /= pivot;
                inverse[i][k] /= pivot;
            }
            for j in 0..8 {
                if j == i {
                    continue;
                }
                let w = a[j][i];
                for k in 0..8 {
                    a[j][k] -= w * a[i][k];
                    inverse[j][k] -= w * inverse[i][k];
                }
            }
        }
        Self {
            modes,
            inverse,
            history: [0.; 8],
            mobility,
        }
    }

    #[inline]
    pub fn step(&mut self, incoming: Ports) -> (Ports, Ports) {
        let rhs = std::array::from_fn(|i| incoming[i] - self.history[i]);
        let force = self.inverse.map(|r| dot(r, rhs));
        let mut history = [0.; 8];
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
        self.history = [0.; 8];
        for m in &mut self.modes {
            m.s = 0.;
            m.t = 0.;
        }
    }
}
